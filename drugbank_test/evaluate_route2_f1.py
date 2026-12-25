"""Replay Route 2 on frozen DDI86 streams with locked and cross-fit calibration."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import softmax, xlogy
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from evaluate_nonparametric_ddi86 import (ARCHIVE, EVENTS, P10, SCOPES, aligned_scores,
                                         original_data, p10_fusion, score_baselines)
from evaluate_single_cold_p10_gate import FEATURES, FOLDS, full_support, neighbor_quality
from nonparametric_ddi86 import Retrieval
from p14_aligned_metrics import metric_draws
from p1_group_metrics import N_CLASSES, cluster_counts, interval
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import SA_DDI, write_json
from train_p10_confirmation import locked_partition, row_hash
from train_p84_confirmation import pair_keys
from audit_p42_repeat import read_json


BASE = ARCHIVE / 'nonparametric-baselines'
OUTPUT = ARCHIVE / 'route2-f1'
TAUS = tuple(i / 10 for i in range(11))
EPSILONS = (1e-6, 1e-4)
L2_GRID = (.1, .01, .001, .0001)
STACK_EPS = 1e-6
ALIASES = {'P10': 'P10', 'HDN': 'HDN', 'target_then_morgan_knn': 'knn',
           'p10_lookup': 'p10_lookup', 'p10_diffusion_backoff': 'p10_diff'}
EXPERTS = ('target_knn', 'morgan_knn', 'target_then_morgan_propagation', 'partner_vote', 'HDN')
FEATURE_NAMES = (*FEATURES, 'vote_entropy', 'hdn_entropy', 'target_best_sim', 'morgan_best_sim',
                 'has_target', 'has_chem')
NONPARAM_COLUMNS = (0, 1, 2, 3, 6, 8, 9, 10, 11)
FAMILIES = ('meta_stack', 'nonparam_stack')
FORMS = ('linear', 'loglinear')
KEY_CONTRASTS = (
    ('P10_LA', 'P10'), ('P10_LA', 'p10_diff_LA'), ('P10_LA', 'knn_LA'),
    ('meta_stack_best_LA', 'P10'), ('meta_stack_best_LA', 'p10_diff_LA'),
    ('meta_stack_best_LA', 'nonparam_stack_best_LA'), ('meta_stack_best_LA', 'knn_LA'),
    ('P10_LA', 'p10_lookup_LA'), ('meta_stack_best_LA', 'p10_lookup_LA'),
)
CHALLENGERS = ('P10_LA', 'meta_stack_best_LA')
COMPETITORS = tuple(name for name in (*ALIASES, 'knn_LA', 'p10_lookup_LA', 'p10_diff_LA',
                                     'knn_LA_posterior', 'p10_lookup_LA_posterior', 'p10_diff_LA_posterior',
                                     'nonparam_stack_best', 'nonparam_stack_best_LA',
                                     'nonparam_stack_best_LA_posterior')
                    if name not in ('HDN', 'P10'))
CONTRASTS = tuple(dict.fromkeys((*KEY_CONTRASTS,
                                 *((arm, base) for arm in CHALLENGERS for base in COMPETITORS))))


@dataclass
class Forecast:
    probability: np.ndarray
    decision: np.ndarray


@dataclass
class Streams:
    frame: pd.DataFrame
    scores: dict
    features: np.ndarray
    active: np.ndarray
    target: np.ndarray
    chemical: np.ndarray


def class_counts(labels):
    return np.bincount(labels, minlength=N_CLASSES)


def log_prior(counts):
    # Keep the empirical prior when all events are present. Give a missing event one count.
    positive = np.maximum(counts, 1)
    return np.log(positive / positive.sum())


def macro_f1(y, decision):
    correct = class_counts(y[y == decision])
    total = class_counts(y) + class_counts(decision)
    return np.divide(2 * correct, total, out=np.zeros(N_CLASSES), where=total > 0).mean()


def point_ap(y, probability, events):
    observed = np.intersect1d(events, y)
    if not len(observed):
        return 0.
    ap = average_precision_score(y[:, None] == observed, probability[:, observed], average=None)
    return float(np.sum(ap) / len(events))


def check_probabilities(scores, n):
    for name, p in scores.items():
        if p.shape != (n, N_CLASSES) or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError(f'Invalid probability array for {name}')
        np.testing.assert_allclose(p.sum(1), 1, atol=2e-6, rtol=0, err_msg=name)


def aligned_arrays(archive, rows, frame):
    for key, expected in (('row', rows.index), ('y', rows.Y), ('head', rows.ID1), ('tail', rows.ID2),
                          ('cold_drug', frame.drug), ('group', frame.group)):
        np.testing.assert_array_equal(archive[key], expected, err_msg=key)


def replay(train, query, hdn, fps, sizes, targets, selected, fusion, frame):
    retrieval = Retrieval(train, frame, fps, targets)
    scores, fixed, chemical, target, propagated = score_baselines(retrieval, selected, fusion, with_support=True)
    vote = fixed['target_then_morgan_knn']
    geometry = neighbor_quality(retrieval, frame, full_support(train), target)
    best = {name: np.zeros(len(frame)) for name in ('target', 'morgan')}
    for offsets, indices, _ in retrieval.groups:
        for name in best:
            best[name][offsets] = retrieval.similarities[name][indices].max(axis=1)
    np.testing.assert_array_equal(target, best['target'] > 0)
    np.testing.assert_array_equal(chemical, best['morgan'] > 0)
    features = np.column_stack((geometry, vote.max(1), hdn.max(1), .5 * np.abs(vote - hdn).sum(1),
                                -xlogy(vote, vote).sum(1), -xlogy(hdn, hdn).sum(1),
                                best['target'], best['morgan'], target, chemical))
    active = np.column_stack((target, chemical, propagated, np.ones((len(frame), 2), dtype=bool)))
    scores.update(HDN=hdn, P10=p10_fusion(hdn, fixed, chemical, target, fusion))
    check_probabilities(scores, len(query))
    return Streams(frame, scores, features, active, target, chemical)


def replay_test(name, train, test, sources, fps, sizes, targets, fusion):
    folder = BASE / name
    result = read_json(folder / 'results.json')
    protocol = read_json(folder / 'protocol.json')
    path = folder / 'test-scores.npz'
    provenance = fingerprint(path)
    if (provenance != result['score_archive'] or result['validation'] != protocol['validation']
            or protocol['train_row_sha256'] != row_hash(train) or protocol['test_row_sha256'] != row_hash(test)):
        raise ValueError(f'{name} disagrees with the archived scores or split')
    frame, _ = group_test_drugs(train, test, fps, sizes)
    original = aligned_scores(sources, test, frame)
    with np.load(path) as archived:
        aligned_arrays(archived, test, frame)
        streams = replay(train, test, archived['HDN'], fps, sizes, targets, result['validation'], fusion, frame)
        np.testing.assert_array_equal(archived['target_neighbor'], streams.target)
        np.testing.assert_array_equal(archived['morgan_neighbor'], streams.chemical)
        for arm, values in streams.scores.items():
            np.testing.assert_allclose(values, archived[arm], atol=1e-7 if arm == 'P10' else 1e-12, rtol=0,
                                       err_msg=f'{name} {arm}')
        for arm in ('P10', 'HDN'):
            np.testing.assert_array_equal(original[arm], archived[arm])
        if 'archived_p10_lookup' in original:
            np.testing.assert_allclose(original['archived_p10_lookup'], archived['p10_lookup'], atol=1e-12, rtol=0)
        y = test.Y.to_numpy()
        for arm in ALIASES:
            p = archived[arm]
            expected = result['metrics']['all']['metrics'][arm]
            actual = (macro_f1(y, p.argmax(1)), point_ap(y, p, EVENTS), (y == p.argmax(1)).mean())
            np.testing.assert_allclose(actual, [expected[k] for k in ('macro_f1', 'macro_ap', 'accuracy')],
                                       atol=2e-12, rtol=0, err_msg=arm)
            streams.scores[arm] = p
    return streams, provenance


def clean_calibration(train, valid, scopes, frame):
    pairs, bank_pairs = pair_keys(valid), pair_keys(train)
    use = np.ones(len(valid), dtype=bool)
    use_bank = np.ones(len(train), dtype=bool)
    overlap = {}
    for name, (scope_train, test, _, _) in scopes.items():
        test_pairs = pair_keys(test)
        same_pair = pairs.isin(test_pairs)
        same_cold = frame.drug.isin(drug_ids(test) - drug_ids(scope_train)).to_numpy()
        bank_overlap = bank_pairs.isin(test_pairs)
        use &= ~(same_pair | same_cold)
        use_bank &= ~bank_overlap
        overlap[name] = dict(validation_test_rows=int(valid.index.isin(test.index).sum()),
                             validation_rows_with_test_pair=int(same_pair.sum()),
                             validation_cold_drugs_also_test_cold=int(frame.drug[same_cold].nunique()),
                             locked_bank_rows_with_test_pair=int(bank_overlap.sum()),
                             retained_validation_test_pairs=int((use & same_pair).sum()))
    if not use.any() or not use_bank.any():
        raise ValueError('No disjoint cold-validation calibration rows or prior bank')
    return use, use_bank, overlap


def load_calibration(train, valid, fps, sizes, targets, selected, fusion):
    path = P10 / 'cold_validation-hdn.npz'
    scored_path = P10 / 'cold_validation-scores.npz'
    frame, _ = group_test_drugs(train, valid, fps, sizes)
    artifacts = {key: fingerprint(P10 / filename) for key, filename in
                 (('split', 'split-lock.json'), ('fusion', 'fusion-lock.json'), ('protocol', 'protocol.json'),
                  ('weights', 'weights.json'), ('checkpoint', 'hdn/best.pt'), ('hdn_scores', path.name),
                  ('relation_scores', scored_path.name), ('relation_results', 'cold_validation-results.json'))}
    for key in ('split', 'protocol', 'weight', 'checkpoint'):
        artifact = artifacts['weights' if key == 'weight' else key]
        if fusion[f'{key}_sha256'] != artifact['sha256']:
            raise ValueError(f'P10 fusion lock differs from {key}')
    report = read_json(P10 / 'cold_validation-results.json')
    if (report['row_sha256'] != row_hash(valid) or report['fusion_sha256'] != artifacts['fusion']['sha256']
            or report['weighting_sha256'] != artifacts['weights']['sha256']):
        raise ValueError('Cold-validation score report differs from its locks')
    with np.load(path) as hdn, np.load(scored_path) as archived:
        for key, values in (('row', valid.index), ('y', valid.Y), ('head', valid.ID1), ('tail', valid.ID2),
                            ('checkpoint', fusion['checkpoint_sha256'])):
            np.testing.assert_array_equal(hdn[key], values)
        aligned_arrays(archived, valid, frame)
        np.testing.assert_array_equal(hdn['p'], archived['hdn'])
        streams = replay(train, valid, hdn['p'], fps, sizes, targets, selected, fusion, frame)
        np.testing.assert_array_equal(streams.target, archived['active'][:, 1])
        np.testing.assert_array_equal(streams.chemical, archived['active'][:, 0])
        for arm, key in (('P10', 'fixed_fallback'), ('HDN', 'hdn'), ('p10_lookup', 'target_retrieval')):
            np.testing.assert_allclose(streams.scores[arm], archived[key], atol=1e-12, rtol=0, err_msg=arm)
    return streams, artifacts


def la_grid(p, y, prior):
    grid = []
    for eps in EPSILONS:
        base = np.log(p.astype(float) + eps)
        grid.extend(dict(eps=eps, tau=tau, macro_f1=macro_f1(y, (base - tau * prior).argmax(1)))
                    for tau in TAUS)
    return dict(best=max(grid, key=lambda entry: entry['macro_f1']), grid=grid)


def forecasts(p, la):
    logits = np.log(p.astype(float) + la['eps']) - la['tau'] * la['prior']
    guess = logits.argmax(1)
    posterior = softmax(logits, axis=1)
    np.testing.assert_array_equal(guess, posterior.argmax(1))
    return Forecast(p, guess), Forecast(posterior, guess)


def add_forecasts(arms, name, probability, setting, prior):
    arms[f'{name}_LA'], arms[f'{name}_LA_posterior'] = forecasts(probability, dict(**setting, prior=prior))


def geo_blend(vote_log, hdn_log, weight):
    return softmax(weight * vote_log + (1 - weight) * hdn_log, axis=1)


def geo_grid(streams, y, prior, weights):
    """Search the full weight pair × epsilon × tau grid using additive confusion counts."""
    vote, hdn = streams.scores['p10_lookup'], streams.scores['HDN']
    masks = (streams.target, streams.chemical & ~streams.target, ~(streams.target | streams.chemical))
    combos = dict(raw=[], adjusted=[])
    support = class_counts(y)
    for eps in EPSILONS:
        # The no-LA candidate is evaluated once at each geometric smoothing epsilon.
        totals = []
        for mask in masks:
            label = y[mask]
            vote_log, hdn_log = np.log(vote[mask] + eps), np.log(hdn[mask].astype(float) + eps)
            route = []
            for w in (weights if mask is not masks[2] else (0.,)):
                p = hdn[mask] if mask is masks[2] else geo_blend(vote_log, hdn_log, w)
                logits = np.log(p.astype(float) + eps)
                decisions = (p.argmax(1), *((logits - tau * prior).argmax(1) for tau in TAUS))
                route.append([(class_counts(guess), class_counts(label[guess == label])) for guess in decisions])
            totals.append(np.asarray(route))
        combined = totals[0][:, None] + totals[1][None, :] + totals[2][0]
        denom = combined[..., 0, :] + support
        per_class = np.divide(2 * combined[..., 1, :], denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
        grid = per_class.mean(axis=-1)
        for i, tau in enumerate((None, *TAUS)):
            best = np.unravel_index(grid[:, :, i].argmax(), grid.shape[:2])
            combos['raw' if tau is None else 'adjusted'].append(
                dict(eps=eps, tau=tau, w_target=weights[best[0]], w_chem=weights[best[1]],
                     macro_f1=float(grid[best[0], best[1], i])))
    return {key: dict(best=max(grid, key=lambda entry: entry['macro_f1']), best_weights_per_eps_tau=grid)
            for key, grid in combos.items()}


def geo_predict(streams, setting):
    vote, hdn = streams.scores['p10_lookup'], streams.scores['HDN']
    p = hdn.astype(float, copy=True)
    eps = setting['eps']
    for mask, key in ((streams.target, 'w_target'), (streams.chemical & ~streams.target, 'w_chem')):
        p[mask] = geo_blend(np.log(vote[mask] + eps), np.log(p[mask] + eps), setting[key])
    return p


def take_streams(streams, mask):
    return Streams(streams.frame.loc[mask].reset_index(drop=True),
                   {name: p[mask] for name, p in streams.scores.items()}, streams.features[mask],
                   streams.active[mask], streams.target[mask], streams.chemical[mask])


def drug_folds(frame, seed):
    drugs = frame.drug.to_numpy(dtype=str)
    folds = np.array_split(np.random.default_rng([8461, seed]).permutation(np.unique(drugs)), FOLDS)
    if any(not len(held) for held in folds):
        raise ValueError('Insufficient cold drugs for four folds')
    return [np.isin(drugs, held) for held in folds]


def audit_folds(rows, frame, folds):
    np.testing.assert_array_equal(np.sum(folds, axis=0), np.ones(len(rows)))
    records = []
    for mask in folds:
        held = sorted(frame.drug[mask].unique())
        if set(held) & set(frame.drug[~mask]):
            raise ValueError('Cold drug in both fold partitions')
        records.append(dict(held_drugs=held, calibration_rows=int((~mask).sum()), scored_rows=int(mask.sum()),
                            calibration_row_sha256=row_hash(rows.loc[~mask]), scored_row_sha256=row_hash(rows.loc[mask])))
    return records


class StackInputs:
    """Aligned feature, expert and availability matrices for one gate family."""

    def __init__(self, streams, family):
        self.experts = EXPERTS if family == 'meta_stack' else EXPERTS[:-1]
        columns = list(range(len(FEATURE_NAMES))) if family == 'meta_stack' else list(NONPARAM_COLUMNS)
        self.names = [FEATURE_NAMES[i] for i in columns]
        self.features = streams.features[:, columns]
        self.p = np.stack([streams.scores[name] for name in self.experts], axis=1)
        self.active = streams.active[:, :len(self.experts)]
        if not self.active.any(axis=1).all():
            raise ValueError('A stacking row has no available expert')

    def design(self, mask, center, scale):
        features = np.clip((self.features[mask] - center) / scale, -5, 5)
        return np.column_stack((np.ones(len(features)), features))

    def fit(self, mask, y, counts, form, l2, device):
        features, active = self.features[mask], self.active[mask]
        center, scale = features.mean(0), features.std(0)
        scale[scale == 0] = 1
        x = self.design(mask, center, scale)
        y = y[mask]
        weights = 1 / np.sqrt(np.maximum(counts[y], 1))
        weights /= weights.sum()
        shape = (x.shape[1], len(self.experts))
        if form == 'linear':
            true_prob = self.p[np.flatnonzero(mask), :, y]

            def objective(beta):
                gate = softmax(np.where(active, x @ beta.reshape(shape), -np.inf), axis=1)
                mixture = (true_prob * gate).sum(1)
                delta = (mixture[:, None] - true_prob) * (weights / (mixture + STACK_EPS))[:, None]
                loss = -weights @ np.log((mixture + STACK_EPS) / (1 + N_CLASSES * STACK_EPS))
                return loss, (x.T @ (gate * delta)).ravel()
        else:
            # L-BFGS line search needs consistent loss and gradient precision near convergence.
            dtype = torch.float64
            logs = torch.as_tensor(np.log(self.p[mask] + STACK_EPS), device=device, dtype=dtype)
            tx = torch.as_tensor(x, device=device, dtype=dtype)
            enabled = torch.as_tensor(active, device=device)
            ty = torch.as_tensor(y, device=device)
            weight = torch.as_tensor(weights, device=device, dtype=dtype)
            true_logs = logs.gather(2, ty[:, None, None].expand(-1, len(self.experts), 1)).squeeze(2)

            def objective(beta):
                coefficient = torch.as_tensor(beta.reshape(shape), device=device, dtype=dtype)
                gate = (tx @ coefficient).masked_fill(~enabled, -torch.inf).softmax(1)
                logits = torch.bmm(gate[:, None, :], logs).squeeze(1)
                logp = logits.log_softmax(1)
                expected = torch.bmm(logs, logp.exp()[:, :, None]).squeeze(2)
                delta = expected - true_logs
                gradient = tx.T @ (weight[:, None] * gate * (delta - (gate * delta).sum(1, keepdim=True)))
                loss = -weight @ logp.gather(1, ty[:, None]).squeeze(1)
                return float(loss), gradient.cpu().numpy().ravel().astype(float)

        def penalized(beta):
            loss, grad = objective(beta)
            return loss + .5 * l2 * (beta @ beta), grad + l2 * beta

        search = minimize(penalized, np.zeros(np.prod(shape)), method='L-BFGS-B', jac=True,
                          options=dict(ftol=1e-8, gtol=2e-6, maxiter=350))
        if not search.success or not np.isfinite(search.fun):
            raise RuntimeError(f'{form} gate optimization failed at L2={l2}: {search.message}')
        return dict(form=form, l2=l2, features=self.names, experts=list(self.experts), center=center.tolist(),
                    scale=scale.tolist(), coefficients=search.x.reshape(shape).tolist(),
                    penalized_nll=float(search.fun), iterations=int(search.nit))

    def predict(self, mask, model):
        if self.names != model['features'] or list(self.experts) != model['experts']:
            raise ValueError('Stack features or expert order differ from the fit')
        x = self.design(mask, np.asarray(model['center']), np.asarray(model['scale']))
        gate = softmax(np.where(self.active[mask], x @ np.asarray(model['coefficients']), -np.inf), axis=1)
        p = self.p[mask]
        if model['form'] == 'linear':
            return np.einsum('nk,nke->ne', gate, p)
        return softmax(np.einsum('nk,nke->ne', gate, np.log(p + STACK_EPS)), axis=1)


def stack_oof(inputs, y, counts, folds, form, l2, device):
    p = np.empty((len(y), N_CLASSES))
    fit_audit = []
    for held in folds:
        fit = inputs.fit(~held, y, counts, form, l2, device)
        p[held] = inputs.predict(held, fit)
        fit_audit.append({key: fit[key] for key in ('iterations', 'penalized_nll')})
    return p, fit_audit


def fit_stacks(streams, y, counts, folds, device):
    locked = {}
    all_rows = np.ones(len(y), dtype=bool)
    for family in FAMILIES:
        inputs = StackInputs(streams, family)
        for form in FORMS:
            print(f'Cold validation CV for {family}_{form}', flush=True)
            grid = []
            for l2 in L2_GRID:
                p, fits = stack_oof(inputs, y, counts, folds, form, l2, device)
                grid.append(dict(l2=l2, raw_macro_f1=macro_f1(y, p.argmax(1)), la=la_grid(p, y, log_prior(counts)),
                                 inner_fits=fits))
            raw = max(grid, key=lambda item: item['raw_macro_f1'])
            adjusted = max(grid, key=lambda item: item['la']['best']['macro_f1'])
            raw_fit = inputs.fit(all_rows, y, counts, form, raw['l2'], device)
            adjusted_fit = raw_fit if raw is adjusted else inputs.fit(all_rows, y, counts, form, adjusted['l2'], device)
            locked[f'{family}_{form}'] = dict(raw_fit=raw_fit, adjusted_fit=adjusted_fit, grid=grid,
                                              raw_oof_f1=raw['raw_macro_f1'], la=adjusted['la']['best'])
    winners = {}
    for family in FAMILIES:
        keys = [f'{family}_{form}' for form in FORMS]
        winners[family] = dict(raw=max(keys, key=lambda key: locked[key]['raw_oof_f1']),
                               adjusted=max(keys, key=lambda key: locked[key]['la']['macro_f1']))
    return locked, winners


def locked_forecasts(streams, counts, calibration):
    arms = {name: Forecast(streams.scores[name], streams.scores[name].argmax(1)) for name in ALIASES}
    prior = log_prior(counts)
    for name, alias in ALIASES.items():
        add_forecasts(arms, alias, arms[name].probability, calibration['la'][alias]['best'], prior)
    p = geo_predict(streams, calibration['geomean']['raw']['best'])
    arms['P10_geomean'] = Forecast(p, p.argmax(1))
    setting = calibration['geomean']['adjusted']['best']
    adjusted = geo_predict(streams, setting)
    add_forecasts(arms, 'P10_geomean', adjusted, setting, prior)
    all_rows = np.ones(len(streams.frame), dtype=bool)
    for family in FAMILIES:
        inputs = StackInputs(streams, family)
        for form in FORMS:
            name = f'{family}_{form}'
            settings = calibration['stacks'][name]
            raw = inputs.predict(all_rows, settings['raw_fit'])
            arms[name] = Forecast(raw, raw.argmax(1))
            adjusted = raw if settings['adjusted_fit'] == settings['raw_fit'] else inputs.predict(
                all_rows, settings['adjusted_fit'])
            add_forecasts(arms, name, adjusted, settings['la'], prior)
        chosen = calibration['selected_stack_forms'][family]
        arms[f'{family}_best'] = arms[chosen['raw']]
        for suffix in ('_LA', '_LA_posterior'):
            arms[f'{family}_best{suffix}'] = arms[f"{chosen['adjusted']}{suffix}"]
    return arms


def crossfit(test, streams, counts, calibration, seed, device):
    """Fit each diagnostic arm on other cold drugs using the archived gate's outer folds."""
    y, prior = test.Y.to_numpy(), log_prior(counts)
    folds = drug_folds(streams.frame, seed)
    audit = audit_folds(test, streams.frame, folds)
    choices = {family: calibration['stacks'][calibration['selected_stack_forms'][family]['adjusted']]
               for family in FAMILIES}
    names = ('crossfit_P10_LA', 'crossfit_p10_diff_LA', *(f'crossfit_{family}_LA' for family in FAMILIES))
    arms = {name: Forecast(np.empty((len(test), N_CLASSES)), np.empty(len(test), dtype=int)) for name in names}
    for held, entry in zip(folds, audit):
        entry['fits'] = {}
        for source, alias in (('P10', 'P10'), ('p10_diffusion_backoff', 'p10_diff')):
            p = streams.scores[source]
            tuning = la_grid(p[~held], y[~held], prior)
            entry['fits'][alias] = tuning
            name = f'crossfit_{alias}_LA'
            setting = tuning['best']
            arms[name].probability[held] = p[held]
            arms[name].decision[held] = (np.log(p[held].astype(float) + setting['eps']) - setting['tau'] * prior).argmax(1)
        # Freeze form and L2 from cold validation. Select LA on inner OOF predictions of the outer fit rows.
        inner_rows = test.loc[~held]
        inner_streams = take_streams(streams, ~held)
        inner_folds = drug_folds(inner_streams.frame, seed)
        entry['inner_folds'] = audit_folds(inner_rows, inner_streams.frame, inner_folds)
        for family, setting in choices.items():
            form, l2 = setting['adjusted_fit']['form'], setting['adjusted_fit']['l2']
            p, fits = stack_oof(StackInputs(inner_streams, family), y[~held], counts, inner_folds, form, l2, device)
            tuning = la_grid(p, y[~held], prior)
            inputs = StackInputs(streams, family)
            fitted = inputs.fit(~held, y, counts, form, l2, device)
            probability = inputs.predict(held, fitted)
            name = f'crossfit_{family}_LA'
            arms[name].probability[held] = probability
            best = tuning['best']
            arms[name].decision[held] = (np.log(probability + best['eps']) - best['tau'] * prior).argmax(1)
            entry['fits'][family] = dict(la=tuning, model=fitted, inner_fits=fits)
    return arms, audit


def assess(y, streams, arms, train_counts, seed, replicates, device):
    drugs, clusters = np.unique(streams.frame.drug, return_inverse=True)
    rng = np.random.default_rng([4078, seed])
    weights = np.vstack((np.ones(len(drugs)), rng.exponential(size=(replicates, len(drugs)))))
    tail = EVENTS[train_counts <= np.quantile(train_counts, .25)]
    head = EVENTS[train_counts >= np.quantile(train_counts, .75)]
    group = streams.frame.group.to_numpy()
    all_rows = np.ones(len(y), dtype=bool)
    scopes = {'all': (all_rows, EVENTS), 'tail_events': (all_rows, tail), 'head_events': (all_rows, head)}
    for name, mask in (('G3', group == 'G3'), ('target_neighbor', streams.target),
                       ('chemical_fallback', streams.chemical & ~streams.target)):
        scopes[name] = mask, np.unique(y[mask])
    need_draws = set(arm for pair in CONTRASTS for arm in pair)
    results = {}
    for scope, (mask, events) in scopes.items():
        if not mask.any():
            results[scope] = dict(rows=0, cold_drugs=0, metrics={})
            continue
        labels, codes = y[mask], clusters[mask]
        included = np.isin(labels, events)
        metrics, all_f1, ap_cache, ap_draw_cache = {}, {}, {}, {}

        def counts(current_codes, values):
            return weights @ cluster_counts(current_codes, values, len(drugs), N_CLASSES)

        support = counts(codes, labels)
        for name, arm in arms.items():
            p, guess = arm.probability[mask], arm.decision[mask]
            hit = guess == labels
            correct = counts(codes[hit], labels[hit])
            total = support + counts(codes, guess)
            values = np.divide(2 * correct, total, out=np.zeros_like(correct), where=total > 0)
            all_f1[name] = values[:, events].mean(1)
            key = id(arm.probability)
            if key not in ap_cache:
                ap_cache[key] = point_ap(labels, p, events)
            metrics[name] = dict(macro_f1=float(all_f1[name][0]), macro_ap=ap_cache[key],
                                 accuracy=float(hit[included].mean()) if included.any() else None,
                                 predicted_head_share=float(np.isin(guess, head).mean()))
            if scope == 'all' and name in need_draws and key not in ap_draw_cache:
                observed = np.unique(labels)
                ap_draw_cache[key] = metric_draws(labels, p, codes, weights, observed, None, device)[:, 1] * (
                    len(observed) / N_CLASSES)
                np.testing.assert_allclose(ap_draw_cache[key][0], ap_cache[key], atol=2e-6, rtol=0)
        differences = {}
        if scope in ('all', 'tail_events', 'head_events'):
            for left, right in CONTRASTS:
                delta = 100 * (all_f1[left] - all_f1[right])
                comparison = dict(macro_f1=interval(delta[0], delta[1:]))
                if scope == 'all':
                    ap_delta = 100 * (ap_draw_cache[id(arms[left].probability)]
                                      - ap_draw_cache[id(arms[right].probability)])
                    point = 100 * (metrics[left]['macro_ap'] - metrics[right]['macro_ap'])
                    comparison['macro_ap'] = interval(point, ap_delta[1:])
                differences[f'{left}_minus_{right}'] = comparison
        results[scope] = dict(rows=int(included.sum()), cold_drugs=int(np.unique(codes[included]).size),
                              events=(events + 1).tolist(), metrics=metrics, differences_pp=differences)
    return results


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.pending.json')
    write_json(pending, content)
    pending.replace(path)


def run(out, replicates, device):
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(SA_DDI))
    sys.path.insert(0, str(here))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    import train_ddi86

    if Path(train_ddi86.__file__).resolve().parent != here:
        raise ImportError('Route 2 requires the repository-local drugbank_test/train_ddi86.py')
    if not (P10 / 'split-lock.json').is_file():
        raise FileNotFoundError('The archived P10 confirmation split lock is required')
    tab = SA_DDI / 'data/drugbank.tab'
    source = fingerprint(tab)
    parts, manifest = locked_partition(P10)
    if source['sha256'] != manifest['source_data_sha256']:
        raise ValueError('DrugBank table differs from the archived split lock')
    files = manifest['mechanism_files']
    channels, provenance, _ = bio2rdf(Path(files[0]['path']).parent)
    if provenance['files'] != files:
        raise ValueError('Bio2RDF mechanism files differ from the archived split lock')
    targets = channels['bio2rdf_target']['profiles']
    fusion = read_json(P10 / 'fusion-lock.json')
    rows, _, _ = load_drug_type_data(tab, SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    fps, sizes = chemistry(drug_ids(rows))
    confirmation = {P10 / 'test-scores.npz': {'HDN': 'hdn', 'P10': 'fixed_fallback',
                                            'archived_p10_lookup': 'target_retrieval'}}
    scopes = {name: original_data(name, rows, split_single_cold_drug_types) for name in SCOPES
              if name != 'p10-confirmation'}
    train, valid = parts['train'], parts['cold_validation']
    scopes['p10-confirmation'] = train, parts['test'], 0, confirmation

    selected = read_json(BASE / 'p10-confirmation' / 'protocol.json')['validation']
    if selected['validation_row_sha256'] != row_hash(valid) or selected['bank_row_sha256'] != row_hash(train):
        raise ValueError('Confirmation retrieval settings refer to a different validation setup')
    print('Reconstructing locked real cold validation', flush=True)
    val_streams, artifacts = load_calibration(train, valid, fps, sizes, targets, selected, fusion)
    clean, safe_bank, overlaps = clean_calibration(train, valid, scopes, val_streams.frame)
    fit_rows = valid.loc[clean]
    fit_streams = take_streams(val_streams, clean)
    del val_streams
    y = fit_rows.Y.to_numpy()
    counts = class_counts(train.Y.to_numpy()[safe_bank])
    prior = log_prior(counts)
    folds = drug_folds(fit_streams.frame, manifest['seed'])
    print(f'Fitting on {len(y):,} disjoint cold-validation rows and {fit_streams.frame.drug.nunique()} cold drugs',
          flush=True)
    stack_locks, winners = fit_stacks(fit_streams, y, counts, folds, device)
    calibration = dict(
        partition='p10-confirmation true cold validation, purged jointly against the five archived tests',
        archived_rows=len(valid), rows=len(fit_rows), row_sha256=row_hash(fit_rows),
        cold_drugs=sorted(fit_streams.frame.drug.unique()), observed_events=len(np.unique(y)),
        removed_rows=valid.index[~clean].tolist(), overlap=overlaps, source_artifacts=artifacts,
        prior_bank_rows=int(safe_bank.sum()), prior_bank_row_sha256=row_hash(train.loc[safe_bank]),
        training_class_counts=counts.tolist(), inner_folds=audit_folds(fit_rows, fit_streams.frame, folds),
        la={alias: la_grid(fit_streams.scores[name], y, prior) for name, alias in ALIASES.items()},
        geomean=geo_grid(fit_streams, y, prior, fusion['grid']),
        stacks=stack_locks, selected_stack_forms=winners,
    )
    limitations = (
        'Route 2 selection uses only the retained real cold-validation labels. The retained calibration pairs and '
        'cold-drug identities are disjoint from all five tests. Its newly computed prior excludes all five tests.',
        'Archived validation HDN and retrieval keep their frozen confirmation training bank. Frozen P10 fusion '
        'weights and confirmation retrieval settings were chosen on the original, unpurged cold validation. '
        'Those upstream inputs have overlap with the historical tests, as recorded in calibration.overlap. '
        'Consequently the four historical evaluations measure transfer of frozen Route 2 parameters, and '
        'the prospective p10-confirmation test is the independently held-out evaluation of the whole pipeline.',
        'Cross-fit arms use labels from other test cold drugs within their own cohort. Their scores are diagnostic.',
    )
    lock_path = out / 'calibration.json'
    save_json(lock_path, calibration)
    reports = {}
    for name, (train, test, seed, sources) in scopes.items():
        start = perf_counter()
        print(f'{name}: replaying and checking {len(test):,} archived test rows', flush=True)
        streams, archived = replay_test(name, train, test, sources, fps, sizes, targets, fusion)
        counts = class_counts(train.Y.to_numpy())
        arms = locked_forecasts(streams, counts, calibration)
        print(f'{name}: four-fold cold-drug cross-fit diagnostic', flush=True)
        diagnostic, outer_folds = crossfit(test, streams, counts, calibration, seed, device)
        arms.update(diagnostic)
        check_probabilities({name: arm.probability for name, arm in arms.items()}, len(test))
        for name_, alias in ALIASES.items():
            if arms[name_].probability is not arms[f'{alias}_LA'].probability:
                raise ValueError(f'{name_} decision-only adjustment changed AP inputs')
        print(f'{name}: scoring and running {replicates:,} paired bootstrap draws', flush=True)
        metrics = assess(test.Y.to_numpy(), streams, arms, counts, seed, replicates, device)
        for original, alias in ALIASES.items():
            zero = metrics['all']['metrics']
            assert zero[original]['macro_ap'] == zero[f'{alias}_LA']['macro_ap']
        contrasts = metrics['all']['differences_pp']
        clears = {arm: all(contrasts[f'{arm}_minus_{base}'][metric]['confidence_interval'][0] > 0
                           for base in COMPETITORS for metric in ('macro_f1', 'macro_ap')) for arm in CHALLENGERS}
        packet = dict(cohort=name, seed=seed, archived_scores=archived, row_sha256=row_hash(test),
                      train_row_sha256=row_hash(train), training_class_counts=counts.tolist(),
                      calibration_lock=fingerprint(lock_path), metrics=metrics, crossfit_folds=outer_folds,
                      bootstrap=dict(seed=[4078, seed], replicates=replicates, device=device, unit='cold drug'),
                      expert_active_rows=dict(zip(EXPERTS, streams.active.sum(0).tolist())),
                      clears_all_paired_comparisons=clears)
        path = out / name / 'results.json'
        save_json(path, packet)
        reports[name] = dict(results=fingerprint(path), metrics=metrics, clears_all_paired_comparisons=clears)
        print(f'{name}: completed in {perf_counter() - start:.1f}s', flush=True)
    summary = dict(calibration=fingerprint(lock_path), source=source, targets=files,
                   code=[fingerprint(here / filename) for filename in
                         (Path(__file__).name, 'evaluate_nonparametric_ddi86.py', 'nonparametric_ddi86.py',
                          'evaluate_single_cold_p10_gate.py', 'train_p10_confirmation.py', 'train_p84_confirmation.py',
                          'p14_aligned_metrics.py', 'p1_group_metrics.py')],
                   features=list(FEATURE_NAMES), nonparam_features=[FEATURE_NAMES[i] for i in NONPARAM_COLUMNS],
                   experts=list(EXPERTS), l2_grid=L2_GRID, la_eps=EPSILONS, tau_grid=TAUS, stack_eps=STACK_EPS,
                   limitations=limitations, key_contrasts=KEY_CONTRASTS, competitors=COMPETITORS,
                   decision_rule='Positive paired 95% lower bounds on both metrics against every listed competitor.',
                   clears_all_cohorts={arm: all(r['clears_all_paired_comparisons'][arm] for r in reports.values())
                                       for arm in CHALLENGERS},
                   metric_definitions=dict(overall='Fixed 86 events. Absent events contribute zero.',
                                           subgroups='G3 and route subsets average observed events.',
                                           class_bands='Bottom and top training-frequency quartiles, inclusive of ties. '
                                                       'All rows enter false positives and AP rankings.',
                                           prior='Disjoint bank for locked tuning, each scope training bank for scoring '
                                                 'and cross-fit. Zero training counts are floored to one.'),
                   results=reports)
    save_json(out / 'summary.json', summary)
    print(f'Saved {out / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--replicates', type=int, default=1000)
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error('--replicates must be positive')
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.out.resolve(), args.replicates, device)


if __name__ == '__main__':
    main()

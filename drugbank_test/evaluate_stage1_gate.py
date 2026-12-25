"""Lock Stage 1 existence gates on disjoint cold validation and replay Phase 3."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import DataStructs
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry
from audit_p42_repeat import read_json
from audit_p83_label_transfer import mechanism_matrix
from benchmark_stage1_negatives import NEG_RATIO, hash_array, inner_split, per_drug, probability_metrics
from evaluate_open_set_screening import (ARCHIVE, CALIBRATION, FUSION, RECALL_KS, REPLICATES, SEEDS, Grid, ap_draws,
                                         archive_check, case_inputs, cohort, conditional_scores, event_recall,
                                         exact_micro, mean_metrics, stage1_metrics, walks, weighted_mean)
from evaluate_route2_f1 import drug_folds, save_json
from nonparametric_ddi86 import normalize, top_weights
from p1_group_metrics import N_CLASSES, interval
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import SA_DDI


HERE = Path(__file__).resolve().parent
PHASE2 = ARCHIVE / 'stage1-neg-benchmark'
PHASE3 = ARCHIVE / 'open-set-screening'
OUT = ARCHIVE / 'stage1-gate'
L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.)
CV_SEED = 42
EPS = 1e-5
EXPERTS = ('S1_target_knn', 'S1_morgan_knn', 'S1_target_diff', 'S1_morgan_diff', 'S1_partner_prior', 'S1_hdn')
FEATURES = ('morgan_best_sim', 'morgan_top20_mean_sim', 'target_best_sim', 'target_top20_mean_sim',
            'has_target', 'log_target_neighbor_scaled', 'partner_deg_rate', 'log_partner_deg_rate',
            'cold_role_tail', 'diff_hdn_abs_gap', 'target_morgan_abs_gap')
CONST = 'S1_const_2way_linear'
TWO = 'S1_gate_2way_linear'
LINEAR = 'S1_gate_multistream_linear'
LOGIT = 'S1_gate_multistream_logit'
NONPARAM_LINEAR = 'S1_gate_nonparam_linear'
NONPARAM_LOGIT = 'S1_gate_nonparam_logit'
BEST = 'S1_gate_best'
NONPARAM_BEST = 'S1_gate_nonparam_best'
HYBRIDS = (TWO, LINEAR, LOGIT)
NONPARAM = (NONPARAM_LINEAR, NONPARAM_LOGIT)
GATES = (CONST, *HYBRIDS, *NONPARAM)
FIXED_BINARY = ('S1_knn', 'S1_diff', 'S1_hdn', 'S1_hybrid_knn', 'S1_hybrid_diff')
ROUTE2 = {'Gate2Way_Route2': TWO, 'GateMultiLin_Route2': LINEAR, 'GateMultiLogit_Route2': LOGIT,
          'GateBest_Route2': BEST}
FIXED_JOINT = {
    'Fixed_Route2': ('S1_hybrid_diff', 'S2_meta_stack', 'E2E_Route2_Full'),
    'Fixed_P10': ('S1_hybrid_diff', 'S2_p10', 'E2E_P10_DiffS1'),
    'E2E_Nonparam_Stack_Ref': ('S1_diff', 'S2_nonparam_stack', 'E2E_Nonparam_Stack'),
    'E2E_KNN_Ref': ('S1_knn', 'S2_knn', 'E2E_KNN'),
    'E2E_Diff_Nonparam_Ref': ('S1_diff', 'S2_p10_diff', 'E2E_Diff_Nonparam'),
}


@dataclass
class CandidateStreams:
    grid: Grid
    experts: np.ndarray
    active: np.ndarray
    features: np.ndarray
    fixed: dict
    g3: np.ndarray


def assert_artifact(path, expected):
    actual = fingerprint(path)
    if actual != expected:
        raise ValueError(f'Archive hash or path differs for {path}')
    return actual


def load_inner_scores(split, protocol, archived):
    if json.loads(json.dumps(split.audit)) != protocol['split'] or protocol['split'] != archived['split']:
        raise ValueError('Inner cold validation differs from Phase 2 split and label hashes')
    root = PHASE2 / 'mixed_hard_bce/best.pt'
    record = archived['metrics']['mixed_hard_bce']
    artifact = assert_artifact(root, record['checkpoint'])
    checkpoint = torch.load(root, map_location='cpu', weights_only=True)
    if (checkpoint['protocol_sha256'] != archived['protocol']['sha256']
            or checkpoint['strategy'] != 'mixed_hard_bce' or checkpoint['epoch'] != record['best_epoch']):
        raise ValueError('Mixed-hard checkpoint differs from its Phase 2 lock')
    final_path = root.with_name('last.pt')
    final = torch.load(final_path, map_location='cpu', weights_only=True)
    if (len(final['history']) != protocol['epochs'] or checkpoint['epoch'] != protocol['epochs']
            or final['protocol_sha256'] != checkpoint['protocol_sha256']
            or final['strategy'] != checkpoint['strategy']
            or final['model'].keys() != checkpoint['model'].keys()):
        raise ValueError('Expected the Phase 2 cache to use the fixed final training epoch')
    for name, weights in final['model'].items():
        torch.testing.assert_close(checkpoint['model'][name], weights, atol=0, rtol=0)
    logits = checkpoint['logits'].numpy()
    if logits.shape != (226, 2, 1283) or logits.shape != split.labels.shape or not np.isfinite(logits).all():
        raise ValueError('Unexpected Phase 2 directed score grid')
    n = len(split.known)
    density = int(split.adjacency.sum()) / (n * (n-1))
    shift = logit(density) - logit(1 / (1+NEG_RATIO))
    np.testing.assert_allclose((density, shift), (protocol['training_density'], record['prior_shift']),
                               atol=2e-14, rtol=0)
    hdn = expit(logits.astype(float) + shift).ravel()
    actual = (average_precision_score(split.labels.ravel(), logits.ravel()),
              np.nanmean(per_drug(split.labels, logits, ())[:, 0]))
    np.testing.assert_allclose(actual, (record['global_aupr'], record['macro_aupr']), atol=2e-12, rtol=0)
    for metric, value in probability_metrics(split.labels, hdn).items():
        np.testing.assert_allclose(value, record['calibration'][metric], atol=2e-12, rtol=0)
    return hdn, dict(checkpoint=artifact, final_epoch_checkpoint=fingerprint(final_path),
                     logits_sha256=hash_array(logits), prior_shift=float(shift),
                     density=density, model_width=protocol['model']['in_features'], epoch=checkpoint['epoch'])


def adjacency_from(train, known):
    index = dict(zip(known, range(len(known))))
    h, t = (train[key].map(index).to_numpy(dtype=np.int64) for key in ('ID1', 'ID2'))
    matrix = np.zeros((len(known), len(known)), dtype=bool)
    matrix[h[h != t], t[h != t]] = True
    return matrix


def purge_calibration(split, cases):
    """Derive exclusions from held-out drug and directed-pair identities only."""
    grid = Grid(split.known, split.cold)
    ids = sorted(set(grid.known) | set(grid.cold) |
                 {drug for _, test, _, _, _ in cases.values() for key in ('ID1', 'ID2') for drug in test[key]})
    index = dict(zip(ids, range(len(ids))))
    head, tail = grid.pairs(np.asarray([index[drug] for drug in np.r_[grid.known, grid.cold]]))
    pairs = head * len(ids) + tail
    bank_h, bank_t = np.nonzero(split.adjacency)
    known_codes = np.asarray([index[drug] for drug in split.known])
    bank = known_codes[bank_h]*len(ids) + known_codes[bank_t]
    cold_by_row = np.repeat(grid.cold, grid.width)
    keep = np.ones(grid.size, dtype=bool)
    matches = {}
    for seed, (_, test, frozen, _, _) in cases.items():
        test_pairs = np.unique(test.ID1.map(index).to_numpy()*len(ids) + test.ID2.map(index).to_numpy())
        same_pair = np.isin(pairs, test_pairs)
        same_cold = np.isin(cold_by_row, frozen.cold)
        keep &= ~(same_pair | same_cold)
        matches[str(seed)] = (same_pair, same_cold, test_pairs)
    audit = {}
    labels = split.labels.ravel()
    for seed, (same_pair, same_cold, test_pairs) in matches.items():
        audit[seed] = dict(overlap_cold_drugs=len(np.unique(cold_by_row[same_cold])),
                           rows_with_test_cold=same_cold.sum().item(), overlap_directed_candidate_pairs=same_pair.sum().item(),
                           overlap_positive_pairs=int((same_pair & labels).sum()),
                           upstream_inner_training_edges_in_test=int(np.isin(bank, test_pairs).sum()),
                           retained_test_pairs=int((keep & same_pair).sum()),
                           retained_test_cold_drugs=len(np.unique(cold_by_row[keep & same_cold])))
        if audit[seed]['retained_test_pairs'] or audit[seed]['retained_test_cold_drugs']:
            raise ValueError(f'Calibration still overlaps seed {seed}')
    if any(audit['42'][name] for name in ('overlap_cold_drugs', 'overlap_directed_candidate_pairs',
                                          'upstream_inner_training_edges_in_test')):
        raise ValueError('Phase 2 overlaps the outer seed-42 test split')
    retained = np.flatnonzero(keep)
    return retained, dict(overlap=audit, source_candidates=grid.size, source_cold_drugs=len(grid.cold),
                          retained_directed_pairs=len(retained), retained_positive_pairs=int(labels[keep].sum()),
                          retained_cold_drugs=len(np.unique(cold_by_row[keep])),
                          retained_cold_drug_ids=np.unique(cold_by_row[keep]).tolist(),
                          retained_positions_sha256=hash_array(retained),
                          removed_directed_pairs=int((~keep).sum()))


def similarities(grid, fps, profiles):
    known, cold = grid.known, grid.cold
    n = len(known)
    reference = [fps[drug] for drug in known]
    ids = np.r_[known, cold]
    morgan = np.asarray([DataStructs.BulkTanimotoSimilarity(fps[drug], reference) for drug in ids])
    target = np.nan_to_num(mechanism_matrix(ids, known, profiles)[0])
    return (morgan[:n], target[:n]), (morgan[n:], target[n:])


def build_streams(grid, adjacency, cold_sim, diffusion, hdn):
    n, c = len(grid.known), len(grid.cold)
    a = adjacency.astype(float)
    morgan, target = cold_sim
    chem_knn, target_knn = (top_weights(sim, 20) for sim in cold_sim)
    chem_walk, target_walk = (normalize(diffusion[channel, 4]) for channel in ('morgan', 'target'))

    def vote(w):
        return np.stack((w @ a, w @ a.T), axis=1).ravel()

    best_morgan, best_target = morgan.max(1), target.max(1)
    has_target, has_morgan = best_target > 0, best_morgan > 0
    has_target_walk, has_morgan_walk = target_walk.any(1), chem_walk.any(1)

    def align(values):
        return np.repeat(values, grid.width)

    mask_target, mask_walk = align(has_target), align(has_target_walk)
    tk, mk, td, md = [vote(w) for w in (target_knn, chem_knn, target_walk, chem_walk)]
    degree = np.tile(np.stack((a.sum(0), a.sum(1))).ravel() / n, c)
    knn, diff = np.where(mask_target, tk, mk), np.where(mask_walk, td, md)
    fixed = dict(S1_partner_prior=degree, S1_knn=knn, S1_diff=diff, S1_hdn=hdn,
                 S1_hybrid_knn=.75*knn+.25*hdn, S1_hybrid_diff=.75*diff+.25*hdn)
    features = np.column_stack((
        align(best_morgan), align((chem_knn*morgan).sum(1)), align(best_target),
        align((target_knn*target).sum(1)), mask_target,
        align(np.log1p((target > 0).sum(1)*(1509./n))), degree, np.log(degree+1e-4),
        np.tile(np.repeat((0., 1.), n), c), np.abs(diff-hdn), mask_target*np.abs(td-md),
    ))
    experts = np.column_stack((tk, mk, td, md, degree, hdn))
    active = np.column_stack((mask_target, align(has_morgan), mask_walk, align(has_morgan_walk),
                              np.ones((grid.size, 2), dtype=bool)))
    if not np.isfinite(features).all() or not np.isfinite(experts).all() or (experts < 0).any() or (experts > 1+1e-12).any():
        raise ValueError('Invalid Stage 1 experts or context')
    return CandidateStreams(grid, experts, active, features, fixed, best_morgan < .40)


def check_phase2_streams(streams, archived):
    path = PHASE2 / 'winning-inner-val-scores.npz'
    stamp = assert_artifact(path, archived['winning_scores'])
    with np.load(path) as z:
        np.testing.assert_array_equal(z['known_drugs'], streams.grid.known)
        np.testing.assert_array_equal(z['cold_drugs'], streams.grid.cold)
        selected = archived['selection']
        if selected['best_knn'] != 'knn_existence_k20' or selected['best_diffusion'] != 'diffusion_existence_h4':
            raise ValueError('Unexpected Phase 2 retrieval selection')
        for arm, key in (('S1_knn', 'best_knn'), ('S1_diff', 'best_diffusion'), ('S1_hybrid_knn', 'best_hybrid')):
            np.testing.assert_allclose(streams.fixed[arm], z[key].ravel(), atol=2e-12, rtol=0, err_msg=arm)
    return stamp


def specification(name):
    if name == CONST:
        return 'two', (), ('S1_diff', 'S1_hdn')
    if name == TWO:
        return 'two', FEATURES, ('S1_diff', 'S1_hdn')
    features = FEATURES if name not in NONPARAM else tuple(f for f in FEATURES if f != 'diff_hdn_abs_gap')
    experts = EXPERTS if name not in NONPARAM else EXPERTS[:-1]
    return ('logit' if name in (LOGIT, NONPARAM_LOGIT) else 'linear'), features, experts


def gate_arrays(streams, rows, model):
    mode, features, experts = model['form'], model['features'], model['experts']
    columns = [FEATURES.index(name) for name in features]
    x = np.clip((streams.features[rows][:, columns] - model['center']) / model['scale'], -5, 5)
    design = np.column_stack((np.ones(len(x)), x))
    if mode == 'two':
        p = np.column_stack([streams.fixed[name][rows] for name in experts])
        return design, p, np.ones_like(p, dtype=bool)
    indices = [EXPERTS.index(name) for name in experts]
    p = streams.experts[rows][:, indices]
    active = streams.active[rows][:, indices]
    if mode == 'logit':
        logits = logit(np.clip(p, EPS, 1-EPS)) * active
        has_target = streams.features[rows, FEATURES.index('has_target')]
        morgan_best = streams.features[rows, FEATURES.index('morgan_best_sim')]
        design = np.column_stack((design, logits, p * active, has_target[:, None] * logits,
                                  morgan_best[:, None] * logits))
    return design, p, active


def design_terms(mode, features, experts):
    terms = ['intercept', *features]
    if mode == 'logit':
        terms.extend(f'{stat}({name})' for stat in ('logit', 'probability', 'has_target_times_logit',
                                                     'morgan_best_sim_times_logit') for name in experts)
    return terms


class GateFit:
    """Use only the fold's fit rows for standardization and the BCE objective."""

    def __init__(self, name, streams, rows, y):
        mode, features, experts = specification(name)
        columns = [FEATURES.index(key) for key in features]
        x = streams.features[rows][:, columns]
        sd = x.std(0)
        sd[sd == 0] = 1
        self.schema = dict(form=mode, features=list(features), experts=list(experts),
                           center=x.mean(0).tolist(), scale=sd.tolist(), terms=design_terms(mode, features, experts))
        design, p, active = gate_arrays(streams, rows, self.schema)
        self.x, self.p, self.active, self.y = (torch.as_tensor(a, device='cuda') for a in (design, p, active, y))
        width = self.x.shape[1]
        self.mode = mode
        self.shape = (width, p.shape[1]) if mode == 'linear' else (width,)

    def fit(self, penalty):
        x, p, y = self.x, self.p, self.y
        scale = 1-2e-12
        n = len(y)
        transform = None
        if self.mode == 'logit':
            # Precondition the correlated log-odds terms without changing the penalty on beta.
            identity = np.eye(x.shape[1])
            ridge = identity.copy()
            ridge[0, 0] = 0
            gram = (x.T @ x).cpu().numpy() / n
            chol = np.linalg.cholesky(.05*gram + penalty*ridge)
            transform = torch.as_tensor(np.linalg.solve(chol.T, identity), device='cuda')

        def objective(flat):
            beta = torch.as_tensor(flat.reshape(self.shape), device='cuda')
            if transform is not None:
                beta = transform @ beta
            logits = x @ beta
            if self.mode == 'logit':
                value = F.binary_cross_entropy_with_logits(logits, y)
                grad = x.T @ ((logits.sigmoid()-y)/n)
            else:
                if self.mode == 'two':
                    alpha = logits.sigmoid()
                    distance = p[:, 0]-p[:, 1]
                    mix = p[:, 1] + alpha*distance
                else:
                    gate = logits.masked_fill(~self.active, -torch.inf).softmax(1)
                    mix = (gate*p).sum(1)
                safe = 1e-12 + scale*mix
                value = F.binary_cross_entropy(safe, y)
                delta = (scale/n)*(safe-y)/(safe*(1-safe))
                if self.mode == 'two':
                    grad = x.T @ (delta*alpha*(1-alpha)*distance)
                else:
                    grad = x.T @ (delta[:, None]*gate*(p-mix[:, None]))
            # Penalize slopes, so the scalar control is free to tune its mix weight.
            slopes = beta[1:]
            value = value + .5*penalty*slopes.square().sum()
            grad[1:] += penalty*slopes
            if transform is not None:
                grad = transform.T @ grad
            return float(value), grad.cpu().numpy().ravel()

        result = minimize(objective, np.zeros(np.prod(self.shape), dtype=float), jac=True, method='L-BFGS-B',
                          options=dict(maxiter=500, ftol=2e-11, gtol=5e-7))
        if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise RuntimeError(f'{self.mode} L-BFGS at L2={penalty}: {result.message}')
        coefficients, gradient = result.x, result.jac
        if transform is not None:
            matrix = transform.cpu().numpy()
            coefficients = matrix @ coefficients
            gradient = np.linalg.solve(matrix.T, gradient)
        return dict(**self.schema, coefficients=coefficients.reshape(self.shape).tolist(), l2=penalty,
                    objective=float(result.fun), iterations=int(result.nit), max_abs_gradient=float(abs(gradient).max()))


def predict_gate(streams, rows, model):
    x, p, active = gate_arrays(streams, rows, model)
    eta = x @ np.asarray(model['coefficients'])
    mode = model['form']
    if mode == 'logit':
        return expit(eta), None
    if mode == 'two':
        alpha = expit(eta)
        weights = np.column_stack((alpha, 1-alpha))
    else:
        eta = np.where(active, eta, -np.inf)
        weights = normalize(np.exp(eta-eta.max(1, keepdims=True)))
        if (weights[~active] != 0).any():
            raise ValueError('Inactive expert received gate weight')
    np.testing.assert_allclose(weights.sum(1), 1., atol=1e-12, rtol=0)
    return (weights*p).sum(1), weights


def fold_metrics(y, score, cluster):
    starts = np.r_[0, np.flatnonzero(np.diff(cluster))+1, len(cluster)]
    aps = [average_precision_score(y[i:j], score[i:j])
           for i, j in zip(starts, starts[1:]) if y[i:j].any()]
    return dict(macro_aupr=float(np.mean(aps)), global_aupr=float(average_precision_score(y, score)),
                **probability_metrics(y, score.astype(float)))


def describe_weights(weights, streams, rows, names):
    if weights is None:
        return None
    has_target = streams.features[rows, FEATURES.index('has_target')].astype(bool)
    g3 = streams.g3[rows//streams.grid.width]
    groups = dict(all=np.ones(len(rows), dtype=bool), has_target=has_target, no_target=~has_target, G3=g3)
    return {key: dict(rows=int(mask.sum()), weights=dict(zip(names, weights[mask].mean(0).tolist())) if mask.any() else {})
            for key, mask in groups.items()}


def score_distribution(streams, rows, scaler=None):
    f = streams.features[rows]

    def stats(p):
        return dict(mean=float(p.mean()), std=float(p.std()), quantiles=np.quantile(p, [0, .01, .5, .99, 1]).tolist())

    features = {key: stats(f[:, j]) for j, key in enumerate(FEATURES)}
    if scaler is not None:
        z = (f - scaler['center']) / scaler['scale']
        for j, name in enumerate(FEATURES):
            features[name].update(mean_in_calibration_sd=float(z[:, j].mean()),
                                  fraction_clipped=float(np.mean(np.abs(z[:, j]) > 5)))
    experts = {}
    for j, name in enumerate(EXPERTS):
        active = streams.active[rows, j]
        p = streams.experts[rows, j]
        experts[name] = dict(active_fraction=float(active.mean()), full=stats(p),
                             active_only=stats(p[active]) if active.any() else None)
    experts.update({name: dict(full=stats(streams.fixed[name][rows])) for name in ('S1_diff', 'S1_knn')})
    return dict(known_drugs=len(streams.grid.known), rows=len(rows), features=features, experts=experts)


def calibrate(streams, retained, inner_truth, smoke):
    cluster = retained // streams.grid.width
    drugs = np.unique(cluster)
    folds = drug_folds(pd.DataFrame({'drug': streams.grid.cold[drugs]}), CV_SEED)
    assigned = np.full(len(retained), -1, dtype=np.int8)
    audit = []
    for fold, held in enumerate(folds):
        use = np.isin(cluster, drugs[held])
        if (assigned[use] >= 0).any() or not use.any():
            raise ValueError('Invalid calibration fold')
        assigned[use] = fold
        audit.append(dict(held_drugs=streams.grid.cold[drugs[held]].tolist(), rows=int(use.sum()),
                          positives=int(inner_truth[retained[use]].sum()),
                          grid_positions_sha256=hash_array(retained[use]),
                          fit_positions_sha256=hash_array(retained[~use])))
    if (assigned < 0).any():
        raise ValueError('Some purged calibration rows have no out-of-fold prediction')
    y = inner_truth[retained]
    if smoke:
        # Exercise all six objectives on real disjoint rows before any test scoring.
        fit = retained[assigned != 0][::13]
        held = retained[assigned == 0][::13]
        for name in GATES:
            model = GateFit(name, streams, fit, inner_truth[fit].astype(float)).fit(0. if name == CONST else .01)
            p, _ = predict_gate(streams, held, model)
            if not np.isfinite(p).all():
                raise ValueError(f'Non-finite smoke score for {name}')
            print(f'{name} smoke converged in {model["iterations"]} iterations', flush=True)
        return None
    fitted, search = {}, {}
    for name in GATES:
        grid = (0.,) if name == CONST else L2_GRID
        oof = np.full((len(grid), len(retained)), np.nan, dtype=np.float32)
        optimizer = {l2: [] for l2 in grid}
        for fold in range(len(folds)):
            hold = assigned == fold
            problem = GateFit(name, streams, retained[~hold], y[~hold].astype(float))
            for i, penalty in enumerate(grid):
                model = problem.fit(penalty)
                oof[i, hold], _ = predict_gate(streams, retained[hold], model)
                optimizer[penalty].append({key: model[key] for key in ('objective', 'iterations', 'max_abs_gradient')})
        if not np.isfinite(oof).all():
            raise ValueError('Incomplete out-of-fold calibration scores')
        scores = [dict(l2=l2, **fold_metrics(y, p, cluster), convergence=optimizer[l2]) for l2, p in zip(grid, oof)]
        winner = max(scores, key=lambda r: r['macro_aupr'])
        model = GateFit(name, streams, retained, y.astype(float)).fit(winner['l2'])
        _, weights = predict_gate(streams, retained, model)
        fitted[name] = model
        search[name] = dict(selected=winner, grid=scores, calibration_weights=describe_weights(
            weights, streams, retained, model['experts']))
        print(f'{name} chose L2={winner["l2"]:g}, OOF macro-AP {100*winner["macro_aupr"]:.2f}%', flush=True)
    winners = {BEST: max(HYBRIDS, key=lambda name: search[name]['selected']['macro_aupr']),
               NONPARAM_BEST: max(NONPARAM, key=lambda name: search[name]['selected']['macro_aupr'])}
    baselines = {name: fold_metrics(y, streams.fixed[name][retained].astype(np.float32), cluster)
                 for name in FIXED_BINARY}
    return dict(folds=audit, l2_grid=L2_GRID, fits=fitted, search=search, winners=winners,
                calibration_fixed=baselines, cv_rng=[8461, CV_SEED])


def phase3_cache(seed, grid, adjacency, frozen, split_lock, hashes):
    folder = PHASE3 / f'seed-{seed}'
    assert_artifact(folder / 'results.json', frozen['results_file'])
    packet = read_json(folder / 'results.json')
    if packet != {k: v for k, v in frozen.items() if k != 'results_file'}:
        raise ValueError(f'Phase 3 seed {seed} results differ from the published summary')
    if (packet['inputs']['split'] != split_lock or packet['row_index_sha256'] != hashes
            or packet['known_drugs'] != grid.known.tolist() or packet['cold_drugs'] != grid.cold.tolist()
            or packet['grid_shape'] != list(grid.shape) or packet['train_directed_pos'] != int(adjacency.sum())):
        raise ValueError(f'Seed {seed} split or directed grid differs from Phase 3')
    lock_path = folder / 'stage1-training-lock.json'
    assert_artifact(lock_path, packet['training_lock'])
    lock = read_json(lock_path)
    if lock['adjacency_sha256'] != hash_array(adjacency) or lock['model_args']['in_features'] != 66:
        raise ValueError(f'Seed {seed} Stage 1 adjacency or model width differs from Phase 3')
    stamp = assert_artifact(folder / 'stage1_scores.npz', packet['stage1_scores'])
    assert_artifact(folder / 'stage1_mixed_hard.pt', packet['stage1_checkpoint'])
    with np.load(stamp['path']) as z:
        np.testing.assert_array_equal(z['known_drugs'], grid.known)
        np.testing.assert_array_equal(z['cold_drugs'], grid.cold)
        np.testing.assert_array_equal(z['checkpoint_sha256'], packet['stage1_checkpoint']['sha256'])
        n = len(grid.known)
        prior = logit(int(adjacency.sum())/(n*(n-1))) - logit(1/(1+NEG_RATIO))
        np.testing.assert_allclose(z['prior_shift'], prior, atol=2e-14, rtol=0)
        hdn = expit(z['logits'].astype(float)+prior)
        np.testing.assert_array_equal(hdn.astype(np.float32), z['S1_hdn'])
        arms = {name: z[name] for name in (*FIXED_BINARY, 'S1_partner_prior')}
    lock2 = read_json(folder / 'frozen-stage2-hdn.json')
    if (lock2['inputs']['checkpoint'] != packet['inputs']['frozen_hdn']
            or lock2['inputs']['known'] != hash_array(grid.known) or lock2['inputs']['cold'] != hash_array(grid.cold)):
        raise ValueError(f'Seed {seed} Stage 2 score cache identity differs')
    hdn2_file = assert_artifact(folder / 'frozen-stage2-hdn.npy', lock2['scores'])
    hdn2 = np.load(hdn2_file['path'], mmap_mode='r')
    if hdn2.shape != (grid.size, N_CLASSES) or hdn2.dtype != np.float32:
        raise ValueError(f'Seed {seed} Stage 2 HDN cache shape or precision differs')
    return arms, hdn, hdn2, dict(stage1=stamp, stage2=hdn2_file, phase3_results=frozen['results_file'],
                                hdn_model_width=lock['model_args']['in_features'])


def bootstrap_binary(y, scores, g3, weights, gpu_weights, clusters):
    point, draws = stage1_metrics(y, scores, g3, weights, gpu_weights, clusters)
    n = len(g3)
    cluster = np.repeat(np.arange(n), len(y)//n)
    denominator = weights @ np.bincount(cluster)
    for name, p in scores.items():
        p = p.astype(float)
        calibration = probability_metrics(y, p)
        delta = p-y
        square = np.bincount(cluster, weights=delta**2)
        bins = np.minimum((p*15).astype(int), 14)
        residuals = np.bincount(15*cluster+bins, weights=delta, minlength=n*15).reshape(n, 15)
        for metric, values in (('brier', (weights @ square)/denominator),
                               ('ece', np.abs(weights @ residuals).sum(1)/denominator)):
            np.testing.assert_allclose(values[0], calibration[metric], atol=2e-12, rtol=0)
            draws[name][metric] = values
            point[name][metric] = calibration[metric]
    return point, draws


def micro_draws(score, codes, weights):
    """Exact weighted micro-AP at positive thresholds, with counts per cold drug."""
    n = weights.shape[1]
    flat = score.reshape(n, -1)
    threshold, inverse = torch.unique(flat.flatten()[codes], sorted=True, return_inverse=True)
    ordered = torch.sort(flat, dim=1).values
    query = threshold.expand(n, -1).contiguous()
    counts = (flat.shape[1] - torch.searchsorted(ordered, query)).double()
    del ordered, query
    drug = codes // flat.shape[1]
    positive = torch.bincount(inverse*n+drug, minlength=len(threshold)*n).reshape(-1, n).T.double()
    estimates = []
    for w in weights.split(128):
        mass = (w @ counts).flip(1)
        increment = (w @ positive).flip(1)
        tp = increment.cumsum(1)
        estimates.append(((tp / mass.clamp_min(1e-100) * increment).sum(1) / tp[:, -1]).cpu().numpy())
    return np.concatenate(estimates)


def joint_draws(probability, events, clusters, g3, tail, weights, gpu_weights):
    """The Phase 3 threshold method, with intervals for every reported metric."""
    score = torch.as_tensor(probability, device='cuda')
    codes = torch.as_tensor(events, device='cuda')
    classes, pairs = codes % N_CLASSES, codes // N_CLASSES
    n_draws = len(weights)
    g3_weights = gpu_weights * torch.as_tensor(g3, device='cuda')
    both = torch.cat((gpu_weights, g3_weights))
    ap = np.zeros((len(both), N_CLASSES))
    observed = np.zeros(N_CLASSES, dtype=bool)
    for event in np.unique(events % N_CLASSES):
        pos = pairs[classes == event]
        observed[event] = bool((g3_weights[0, clusters[pos]] > 0).any())
        ap[:, event], _ = ap_draws(score[:, event], pos, clusters, both)
    recall = event_recall(score, codes, len(g3))
    draws = dict(macro_aupr=ap[:n_draws].mean(1), tail_macro_aupr=ap[:n_draws, tail].mean(1),
                 G3_macro_aupr=ap[n_draws:, observed].mean(1), micro_aupr=micro_draws(score, codes, gpu_weights))
    draws.update({key: weighted_mean(value, weights) for key, value in recall.items()})
    return {key: float(value[0]) for key, value in draws.items()}, draws


def smoke_exact_metrics():
    rng = np.random.default_rng(42)
    data = rng.integers(0, 7, size=(24, N_CLASSES)).astype(np.float32)/6
    truth = np.zeros_like(data, dtype=bool)
    truth[(0, 0, 2, 8, 12, 16, 21), (0, 1, 0, 1, 2, 2, 3)] = True
    cluster = np.repeat(np.arange(3), 8)
    codes = np.flatnonzero(truth)
    w = np.vstack((np.ones(3), rng.exponential(size=(4, 3))))
    g3 = np.array([True, False, True])
    tail = np.arange(N_CLASSES) < 3
    point, draws = joint_draws(data, codes, torch.as_tensor(cluster, device='cuda'), g3, tail, w,
                              torch.as_tensor(w, device='cuda'))
    for i, weights in enumerate(w):
        avg = lambda y, p, j, w: sum(average_precision_score(y[:, c], p[:, c], sample_weight=w)
                                     for c in j if y[:, c].any()) / len(j)
        row_weights = weights[cluster]
        expected = [avg(truth, data, np.arange(N_CLASSES), row_weights),
                    avg(truth, data, np.flatnonzero(tail), row_weights)]
        mask = g3[cluster]
        expected.append(avg(truth[mask], data[mask], np.flatnonzero(truth[mask].any(0)), row_weights[mask]))
        expected.append(average_precision_score(truth.ravel(), data.ravel(),
                                                sample_weight=np.repeat(row_weights, N_CLASSES)))
        np.testing.assert_allclose([draws[name][i] for name in
                                    ('macro_aupr', 'tail_macro_aupr', 'G3_macro_aupr', 'micro_aupr')],
                                   expected, atol=2e-12, rtol=0)
    micro = exact_micro(torch.as_tensor(data, device='cuda'), torch.as_tensor(codes, device='cuda'))
    np.testing.assert_allclose(point['micro_aupr'], micro, atol=2e-12, rtol=0)
    expected_recall = per_drug(truth.reshape(3, -1), data.reshape(3, -1))
    for i, k in enumerate(RECALL_KS, 1):
        np.testing.assert_allclose(draws[f'recall_at_{k}'], weighted_mean(expected_recall[:, i], w),
                                   atol=2e-12, rtol=0)
    print('Exact joint metrics and weighted draws matched sklearn and fractional Recall@K', flush=True)


def paired(left, right, draws):
    results, shared = {}, {}
    for metric, values in left.items():
        delta = 100*(values-right[metric])
        results[metric] = interval(delta[0], delta[1:draws+1])
        shared[metric] = delta[draws+1:]
    return results, shared


def comparisons(binary, joint, winners, draws):
    refs = {}
    match = {CONST: NONPARAM_LINEAR, TWO: NONPARAM_LINEAR, LINEAR: NONPARAM_LINEAR, LOGIT: NONPARAM_LOGIT,
             BEST: NONPARAM_LOGIT if winners[BEST] == LOGIT else NONPARAM_LINEAR}
    for arm, pure in match.items():
        for base in ('S1_hybrid_diff', 'S1_diff', pure):
            refs[f'stage1/{arm}_minus_{base}'] = binary[arm], binary[base]
    for arm, base in ((TWO, CONST), (BEST, NONPARAM_BEST), (NONPARAM_BEST, 'S1_diff')):
        refs[f'stage1/{arm}_minus_{base}'] = binary[arm], binary[base]
    for arm in (*ROUTE2, 'Const2Way_Route2'):
        for base in ('Fixed_Route2', 'E2E_Nonparam_BothGated'):
            refs[f'joint/{arm}_minus_{base}'] = joint[arm], joint[base]
    for arm, base in (('GateBest_P10', 'Fixed_P10'), ('GateBest_Route2', 'E2E_Nonparam_Stack_Ref'),
                      ('GateBest_Route2', 'E2E_KNN_Ref'), ('Gate2Way_Route2', 'Const2Way_Route2')):
        refs[f'joint/{arm}_minus_{base}'] = joint[arm], joint[base]
    point, samples = {}, {}
    for name, (left, right) in refs.items():
        point[name], samples[name] = paired(left, right, draws)
    return point, samples


def compare_metrics(actual, expected, label):
    differences = {name: float(actual[name]-value) for name, value in expected.items()}
    np.testing.assert_allclose(list(differences.values()), 0., atol=2e-6, rtol=0, err_msg=label)
    return differences


def check_reference_intervals(binary, joint, frozen, draws):
    refs = [
        ('stage1/S1_hybrid_diff_minus_S1_diff', binary['S1_hybrid_diff'], binary['S1_diff']),
        ('stage1/S1_hybrid_knn_minus_S1_knn', binary['S1_hybrid_knn'], binary['S1_knn']),
        ('stage1/S1_hybrid_diff_minus_S1_knn', binary['S1_hybrid_diff'], binary['S1_knn']),
        ('e2e/E2E_Route2_Full_minus_E2E_P10_DiffS1', joint['Fixed_Route2'], joint['Fixed_P10']),
        ('e2e/E2E_Route2_Full_minus_E2E_Nonparam_Stack', joint['Fixed_Route2'], joint['E2E_Nonparam_Stack_Ref']),
    ]
    maximum = 0.
    for key, left, right in refs:
        got, _ = paired(left, right, draws)
        for name, expected in frozen['contrasts_pp'][key].items():
            a = [got[name]['estimate'], *got[name]['confidence_interval']]
            b = [expected['estimate'], *expected['confidence_interval']]
            np.testing.assert_allclose(a, b, atol=2e-4, rtol=0, err_msg=f'{key} {name}')
            maximum = max(maximum, float(abs(np.subtract(a, b)).max()))
    return maximum


def evaluate_case(seed, case, frozen, fps, profiles, fusion, conditional, calibration,
                  shared_weights, shared_index, smoke):
    start = perf_counter()
    train, test, grid, split_lock, hashes = case
    adjacency = adjacency_from(train, grid.known)
    fixed, hdn, hdn2, cache = phase3_cache(seed, grid, adjacency, frozen, split_lock, hashes)
    _, baseline, settings = case_inputs(seed)
    assert_artifact(baseline, frozen['inputs']['baseline'])
    train_sim, cold_sim = similarities(grid, fps, profiles)
    diffusion = walks(train_sim, cold_sim, {4, settings['target_then_morgan_propagation'],
                                           settings['p10_diffusion_backoff']})
    streams = build_streams(grid, adjacency, cold_sim, diffusion, hdn)
    replay = {}
    for name, archived in fixed.items():
        if archived.shape != (grid.size,) or not np.isfinite(archived).all():
            raise ValueError(f'Seed {seed} invalid Stage 1 cache for {name}')
        replay[name] = float(abs(streams.fixed[name] - archived).max())
        np.testing.assert_allclose(streams.fixed[name], archived, atol=1e-6, rtol=0, err_msg=name)
    s2 = conditional_scores(train, grid, cold_sim, diffusion, hdn2, settings, fusion, conditional)
    pos, events, cold_drugs = grid.map_test(test)
    if hash_array(events) != frozen['pair_events_sha256'] or hash_array(pos) != frozen['test_rows_to_grid_sha256']:
        raise ValueError(f'Seed {seed} candidate labels differ from Phase 3')
    groups = np.repeat(np.where(cold_sim[0].max(1) >= .60, 'G1', np.where(streams.g3, 'G3', 'G2')), grid.width)
    alignment = archive_check(seed, test, pos, cold_drugs, groups, s2)
    if alignment != frozen['verified_archive_alignment']:
        raise ValueError(f'Seed {seed} conditional score replay differs from Phase 3')
    truth = np.zeros(grid.size, dtype=bool)
    truth[events // N_CLASSES] = True
    counts = np.bincount(train.Y, minlength=N_CLASSES)
    tail = counts <= np.quantile(counts, .25)
    np.testing.assert_array_equal(np.flatnonzero(tail)+1, frozen['tail_classes'])
    draws = 4 if smoke else REPLICATES
    weights = np.vstack((np.ones(len(grid.cold)),
                         np.random.default_rng([4078, seed]).exponential(size=(draws, len(grid.cold))),
                         shared_weights[:draws, [shared_index[drug] for drug in grid.cold]]))
    gpu_weights = torch.as_tensor(weights, device='cuda')
    clusters = torch.arange(len(grid.cold), device='cuda').repeat_interleave(grid.width)
    torch.cuda.empty_cache()
    scores = {name: fixed[name] for name in FIXED_BINARY}
    systems = {name: (s1, s2) for name, (s1, s2, _) in FIXED_JOINT.items()}
    gate_weights = {}
    positions = np.arange(grid.size)
    if not smoke:
        for name, model in calibration['fits'].items():
            p, g = predict_gate(streams, positions, model)
            if not np.isfinite(p).all() or (p < 0).any() or (p > 1+1e-12).any():
                raise ValueError(f'Seed {seed} invalid score for {name}')
            scores[name] = p.astype(np.float32)
            gate_weights[name] = describe_weights(g, streams, positions, model['experts'])
        systems.update({name: (s1, 'S2_meta_stack') for name, s1 in ROUTE2.items()})
        systems.update(Const2Way_Route2=(CONST, 'S2_meta_stack'), GateBest_P10=(BEST, 'S2_p10'),
                       E2E_Nonparam_BothGated=(NONPARAM_BEST, 'S2_nonparam_stack'))
    print(f'Seed {seed} scoring full directed binary pool', flush=True)
    binary, binary_draws = bootstrap_binary(truth, scores, streams.g3, weights, gpu_weights, clusters)
    binary_parity = {name: compare_metrics(binary[name], frozen['stage1'][name], name) for name in FIXED_BINARY}
    if not smoke:
        for alias, name in calibration['winners'].items():
            scores[alias], binary[alias], binary_draws[alias] = scores[name], binary[name], binary_draws[name]
    joint, joint_boot, seen = {}, {}, {}
    for name, (first, second) in systems.items():
        source = first if smoke else calibration['winners'].get(first, first)
        if (source, second) not in seen:
            print(f'Seed {seed} ranking {name}', flush=True)
            probability = scores[first][:, None] * s2[second]
            seen[source, second] = joint_draws(probability, events, clusters, streams.g3, tail, weights, gpu_weights)
            del probability
        joint[name], joint_boot[name] = seen[source, second]
    parity = {name: compare_metrics(joint[name], frozen['end_to_end'][ref], name)
              for name, (_, _, ref) in FIXED_JOINT.items()}
    print(f'Seed {seed} Phase 3 parity passed in {perf_counter()-start:.1f}s', flush=True)
    if smoke:
        return None, None
    interval_parity = check_reference_intervals(binary_draws, joint_boot, frozen, draws)
    contrasts, shared = comparisons(binary_draws, joint_boot, calibration['winners'], draws)
    packet = dict(seed=seed, rows=grid.size, cold_drugs=len(grid.cold), positives=int(truth.sum()),
                  true_pair_events=len(events), G3_cold_drugs=int(streams.g3.sum()), split=split_lock,
                  grid=dict(known_drugs=grid.known.tolist(), cold_drugs=grid.cold.tolist(), shape=list(grid.shape)),
                  caches=cache, stage1_archive_replay_max_abs=replay, stage2_alignment=alignment,
                  phase3_binary_differences=binary_parity, phase3_joint_differences=parity,
                  phase3_interval_max_abs_delta_pp=interval_parity,
                  stage1=binary, joint=joint, contrasts_pp=contrasts, gate_weights=gate_weights,
                  systems={name: list(arms) for name, arms in systems.items()},
                  distribution=score_distribution(streams, positions, calibration['fits'][TWO]),
                  seconds=perf_counter()-start)
    return packet, shared


def run(out, smoke):
    if not torch.cuda.is_available():
        raise RuntimeError('The exact Phase 3 bootstrap and gate fits require CUDA')
    start = perf_counter()
    sys.path.insert(0, str(SA_DDI))
    sys.path.insert(0, str(HERE))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    import train_ddi86

    if Path(train_ddi86.__file__).resolve().parent != HERE:
        raise ImportError('Expected the repository-local train_ddi86')
    p2_summary_path, p3_summary_path = PHASE2 / 'summary.json', PHASE3 / 'summary.json'
    p2, p3 = read_json(p2_summary_path), read_json(p3_summary_path)
    protocol_path = PHASE2 / 'protocol.json'
    protocol_artifact = assert_artifact(protocol_path, p2['protocol'])
    protocol = read_json(protocol_path)
    fusion_artifact = assert_artifact(FUSION, p3['inputs']['fusion'])
    conditional_artifact = assert_artifact(CALIBRATION, p3['inputs']['calibration'])
    fusion, conditional = read_json(FUSION), read_json(CALIBRATION)
    source = assert_artifact(SA_DDI / 'data/drugbank.tab', p3['inputs']['source'])
    if p3['seeds'] != list(SEEDS):
        raise ValueError('Unexpected Phase 3 seed cohort')
    split = inner_split()
    rows, _, _ = load_drug_type_data(Path(source['path']), SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    cases = {seed: cohort(rows, split_single_cold_drug_types, seed) for seed in SEEDS}
    del rows
    retained, audit = purge_calibration(split, cases)
    print(f'Calibration exclusions verified, {audit["retained_cold_drugs"]} cold drugs and '
          f'{len(retained):,} directed pairs retained from {split.labels.size:,}', flush=True)
    hdn, inner_scores = load_inner_scores(split, protocol, p2)
    mechanism = protocol['target_source']
    channels, provenance, _ = bio2rdf(Path(mechanism[0]['path']).parent)
    if mechanism != provenance['files'] or mechanism != p3['inputs']['targets']:
        raise ValueError('Bio2RDF profiles differ from the frozen suites')
    profiles = channels['bio2rdf_target']['profiles']
    grid = Grid(split.known, split.cold)
    ids = set(grid.known) | set(grid.cold)
    for _, _, test_grid, _, _ in cases.values():
        ids.update(test_grid.known)
        ids.update(test_grid.cold)
    fps, _ = chemistry(ids)
    train_sim, cold_sim = similarities(grid, fps, profiles)
    diffusion = walks(train_sim, cold_sim, {4})
    inner = build_streams(grid, split.adjacency, cold_sim, diffusion, hdn)
    phase2_replay = check_phase2_streams(inner, p2)
    print('Phase 2 checkpoint, scores and retrieval matched', flush=True)
    if smoke:
        smoke_exact_metrics()
    calibration = calibrate(inner, retained, split.labels.ravel(), smoke)
    limitations = (
        'Gate fitting and selection use the purged Phase 2 cold validation only. Exclusions use directed-pair '
        'identity and the cold-role drug identity. No Phase 3 event labels enter gate fitting.',
        'The cached Phase 2 mixed-hard selection equals its fixed final-epoch weights. Seed 42 is independent of '
        'the complete Stage 1 pipeline. Phase 2 inner training shares historical test '
        'edges with seeds 1002 and 1005, so those are frozen Stage 1 gate transfers.',
        'Joint scores also inherit frozen Phase 1 Stage 2 calibration and P10 provenance, including the historical '
        'overlap documented there. Phase 2 Stage 1 has 55 input channels and Phase 3 Stage 1 has 66. '
        'The gate receives the same prior-shifted probability scale, with distribution shifts logged per split.',
    )
    inputs = dict(evaluator=fingerprint(Path(__file__)), source=source, phase2=protocol_artifact,
                  phase2_summary=fingerprint(p2_summary_path), phase3=fingerprint(p3_summary_path),
                  fusion=fusion_artifact, conditional=conditional_artifact, bio2rdf=mechanism)
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
        calibration.update(purge=audit, phase2_scores=inner_scores, phase2_replay=phase2_replay, inputs=inputs,
                           distribution=score_distribution(inner, retained, calibration['fits'][TWO]),
                           loss='Unweighted mean binary cross-entropy. L2 penalizes slopes. '
                                'The constant control fits its intercept without a penalty.',
                           limitations=limitations)
        lock = out / 'calibration.json'
        save_json(lock, calibration)
        calibration = read_json(lock)
        print(f'Locked {calibration["winners"]} before test scoring', flush=True)
    del inner, train_sim, cold_sim, diffusion
    all_drugs = sorted({drug for _, _, grid, _, _ in cases.values() for drug in grid.cold})
    shared_index = {d: i for i, d in enumerate(all_drugs)}
    shared_weights = np.random.default_rng([4078, 0]).exponential(size=(REPLICATES, len(all_drugs)))
    results, draws = {}, {}
    for seed in SEEDS:
        packet, samples = evaluate_case(seed, cases[seed], p3['results'][str(seed)], fps, profiles, fusion, conditional,
                                        calibration, shared_weights, shared_index, smoke)
        if not smoke:
            folder = out / f'seed-{seed}'
            folder.mkdir(exist_ok=True)
            path = folder / 'results.json'
            packet['calibration'] = fingerprint(lock)
            pending = folder / 'shared-bootstrap.pending.npz'
            saved = folder / 'shared-bootstrap.npz'
            np.savez_compressed(pending, **{f'{key}@{metric}': samples[key][metric]
                                            for key in samples for metric in samples[key]})
            pending.replace(saved)
            packet['shared_bootstrap'] = fingerprint(saved)
            save_json(path, packet)
            results[str(seed)] = dict(packet, artifact=fingerprint(path))
            draws[str(seed)] = samples
    if smoke:
        print('Smoke passed on Phase 2 and all three frozen full grids', flush=True)
        return
    mean = {key: mean_metrics([r[key] for r in results.values()]) for key in ('stage1', 'joint')}
    mean['contrasts_pp'] = {}
    for name, metrics in results[str(SEEDS[0])]['contrasts_pp'].items():
        mean['contrasts_pp'][name] = {}
        for metric in metrics:
            point = np.mean([r['contrasts_pp'][name][metric]['estimate'] for r in results.values()])
            values = np.mean([d[name][metric] for d in draws.values()], axis=0)
            mean['contrasts_pp'][name][metric] = interval(point, values)
    summary = dict(seeds=list(SEEDS), winners=calibration['winners'], calibration=fingerprint(lock), inputs=inputs,
                   results=results, mean=mean, limitations=limitations,
                   bootstrap=dict(draws=REPLICATES, unit='cold drug', per_seed_rng=[4078, 'seed'], mean_rng=[4078, 0]),
                   seconds=perf_counter()-start)
    save_json(out / 'summary.json', summary)
    print(f'Saved {out / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--smoke', action='store_true', help='Check optimizer and all frozen reference metrics.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.out.resolve(), args.smoke)


if __name__ == '__main__':
    main()

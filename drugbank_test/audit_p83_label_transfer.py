"""Test same-partner, same-role DDI label transfer from frozen training neighbors."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from audit_p42_repeat import read_json
from audit_p4_scaffold_robustness import performance
from p14_aligned_metrics import METRIC_NAMES, metric_draws
from p1_group_metrics import N_CLASSES, interval
from p8_mechanism_sources import bio2rdf
from train_ddi86 import SA_DDI, audit_split, write_json


K = 5
MECHANISM_METHODS = ('B_target', 'C_enzyme', 'E_joint')
METHODS = ('A_chemical', *MECHANISM_METHODS, *(f'D_{m[2:]}' for m in MECHANISM_METHODS))
STRONG_JACCARD = .50
STRONG_SHARED = 2


def partner_index(train, training):
    """Use a drug once per direction, with its observed training event distribution."""
    lookup = {drug: index for index, drug in enumerate(training)}
    index = {}
    for first, second, role in (('ID1', 'ID2', 'head'), ('ID2', 'ID1', 'tail')):
        for partner, pairs in train.groupby(second, sort=False):
            candidates = sorted(pairs[first].unique())
            code = pd.Categorical(pairs[first], categories=candidates).codes.astype(np.int64)
            events = pairs.Y.to_numpy()
            counts = np.bincount(code*N_CLASSES+events, minlength=len(candidates)*N_CLASSES)
            counts = counts.reshape(len(candidates), N_CLASSES)
            index[partner, role] = (np.array([lookup[drug] for drug in candidates]),
                                    counts / counts.sum(axis=1, keepdims=True))
    return index


def mechanism_matrix(cold, training, profiles):
    sets = [profiles.get(drug, frozenset()) for drug in training]
    degrees = np.array([len(profile) for profile in sets])
    jaccard = np.full((len(cold), len(training)), np.nan)
    shared = np.zeros_like(jaccard, dtype=np.int32)
    for i, drug in enumerate(cold):
        query = profiles.get(drug)
        if not query:
            continue
        shared[i] = [len(query & candidate) for candidate in sets]
        known = degrees > 0
        jaccard[i, known] = shared[i, known] / (len(query) + degrees[known] - shared[i, known])
    return jaccard, shared, degrees


def neighbor_weights(scores, usable):
    """Weight the best K neighbors, averaging possible choices at the boundary tie."""
    weights = np.zeros_like(scores)
    eligible = scores[usable]
    if not len(eligible):
        return weights
    boundary = np.partition(eligible, max(len(eligible)-K, 0))[max(len(eligible)-K, 0)]
    above = usable & (scores > boundary)
    tied = usable & (scores == boundary)
    weights[above] = scores[above]
    weights[tied] = scores[tied] * (min(len(eligible), K)-above.sum()) / tied.sum()
    return weights / weights.sum()


def random_neighbor_expectation(weights, strata, labels):
    """Expected vote under random neighbors matched on each selected degree profile."""
    result = np.zeros(N_CLASSES)
    alternatives = False
    for group in np.unique(strata[weights > 0]):
        pool = strata == group
        result += weights[pool].sum() * labels[pool].mean(axis=0)
        alternatives |= bool((pool & (weights == 0)).any())
    return result, alternatives


def retrieve(frame, train, fingerprints, profiles, *, g3_only=True):
    """Return probabilities and usability using test identifiers, never their events."""
    training = sorted(drug_ids(train))
    cold = sorted(frame.drug.unique())
    assert not set(cold) & set(training)
    lookup = {drug: index for index, drug in enumerate(cold)}
    train_fps = [fingerprints[d] for d in training]
    chem = np.array([DataStructs.BulkTanimotoSimilarity(fingerprints[d], train_fps) for d in cold])
    if g3_only and not (chem < .40).all():
        raise ValueError('Expected all queries to be G3')
    target, target_shared, target_degree = mechanism_matrix(cold, training, profiles['target'])
    enzyme, enzyme_shared, enzyme_degree = mechanism_matrix(cold, training, profiles['enzyme'])
    # Code the exact pair of annotation degrees; zero retains missingness in the match.
    dual_degree = target_degree * (1 + enzyme_degree.max()) + enzyme_degree
    known = np.isfinite(target).astype(int) + np.isfinite(enzyme).astype(int)
    mechanism = np.divide(np.nan_to_num(target) + np.nan_to_num(enzyme), known,
                          out=np.zeros_like(target), where=known > 0)
    mechanisms = {'B_target': (target, target > 0, target_degree),
                  'C_enzyme': (enzyme, enzyme > 0, enzyme_degree),
                  'E_joint': (.5 * (chem + mechanism), (target > 0) | (enzyme > 0), dual_degree)}
    strong = ((target >= STRONG_JACCARD) & (target_shared >= STRONG_SHARED)
              | (enzyme >= STRONG_JACCARD) & (enzyme_shared >= STRONG_SHARED))
    index = partner_index(train, training)
    prior = np.bincount(train.Y.to_numpy(), minlength=N_CLASSES).astype(float)
    prior /= prior.sum()
    probabilities = {name: np.empty((len(frame), N_CLASSES), dtype=np.float64) for name in METHODS}
    effective = {name: np.zeros(len(frame), dtype=bool) for name in METHODS}
    alternatives = {name: np.zeros(len(frame), dtype=bool) for name in MECHANISM_METHODS}
    exact_partner, strong_neighbor = np.zeros(len(frame), bool), np.zeros(len(frame), bool)
    candidate_counts = np.zeros(len(frame), dtype=int)
    for i, record in enumerate(frame.itertuples(index=False)):
        row = lookup[record.drug]
        candidates, labels = index.get((record.partner, record.cold_role), (None, None))
        if candidates is None:
            for result in probabilities.values():
                result[i] = prior
            continue
        exact_partner[i], candidate_counts[i] = True, len(candidates)
        strong_neighbor[i] = strong[row, candidates].any()
        scores = chem[row, candidates]
        weights = neighbor_weights(scores, scores > 0)
        effective['A_chemical'][i] = weights.any()
        base = weights @ labels if weights.any() else labels.mean(axis=0)
        probabilities['A_chemical'][i] = base
        for method, (scores, usable, degrees) in mechanisms.items():
            matched = f'D_{method[2:]}'
            mask = usable[row, candidates]
            if mask.any():
                weights = neighbor_weights(scores[row, candidates], mask)
                probabilities[method][i] = weights @ labels
                probabilities[matched][i], alternatives[method][i] = random_neighbor_expectation(
                    weights, degrees[candidates], labels)
                effective[method][i] = effective[matched][i] = True
            else:
                probabilities[method][i] = probabilities[matched][i] = base

    for result in probabilities.values():
        np.testing.assert_allclose(result.sum(axis=1), 1, rtol=0, atol=1e-12)
        if not np.isfinite(result).all() or (result < 0).any():
            raise ValueError('Non-finite or negative vote probabilities')
    np.testing.assert_array_equal(effective['E_joint'], effective['B_target'] | effective['C_enzyme'])
    return probabilities, effective, alternatives, exact_partner, strong_neighbor, candidate_counts


def counts(mask, drugs):
    return dict(rows=int(mask.sum()), drugs=int(np.unique(drugs[mask]).size))


def evaluate(frame, y, probabilities, effective, alternatives, partner, strong, candidate_counts, seed):
    drugs = frame.drug.to_numpy(dtype=str)
    all_rows = np.ones(len(frame), dtype=bool)
    cohorts = {'all_G3': all_rows, 'any_mechanism': effective['E_joint'],
               'both_mechanisms': effective['B_target'] & effective['C_enzyme'],
               'target_available': effective['B_target'], 'enzyme_available': effective['C_enzyme'],
               'strong_mechanism': strong}
    comparisons = {}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for cohort, mask in cohorts.items():
        info = counts(mask, drugs)
        if not mask.any():
            comparisons[cohort] = info
            continue
        labels = y[mask].copy()
        events = np.unique(labels)
        heldout, groups = np.unique(drugs[mask], return_inverse=True)
        rng = np.random.default_rng(seed)
        cluster_draws = np.vstack([np.ones(len(heldout)), rng.exponential(size=(1000, len(heldout)))])
        metrics, draws = {}, {}
        for method, p in probabilities.items():
            p_subset = p[mask]
            metrics[method] = dict(**performance(labels, p_subset),
                                   retrieval=counts(effective[method][mask], drugs[mask]))
            if cohort in ('all_G3', 'any_mechanism', 'both_mechanisms'):
                draws[method] = metric_draws(labels, p_subset, groups, cluster_draws, events, None, device)
                expected = [metrics[method]['macro_f1'], metrics[method]['macro_ap'],
                            1 - metrics[method]['error_rate'], metrics[method]['mean_true_probability']]
                np.testing.assert_allclose(draws[method][0], expected, atol=5e-6, rtol=0)
        contrasts = {}
        if draws:
            for method in MECHANISM_METHODS:
                for reference in ('A_chemical', f'D_{method[2:]}'):
                    difference = 100 * (draws[method]-draws[reference])
                    contrasts[f'{method}_minus_{reference}'] = {
                        metric: interval(difference[0, i], difference[1:, i]) for i, metric in enumerate(METRIC_NAMES)
                    }
        comparisons[cohort] = dict(**info, events=len(events), models=metrics, paired_differences_pp=contrasts)
    return dict(cohorts=comparisons, exact_partner_role=counts(partner, drugs),
                median_candidates_when_partner_role_found=float(np.median(candidate_counts[partner])),
                alternative_degree_matched_neighbors={m: counts(support, drugs) for m, support in alternatives.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('formal', 'bio2rdf', 'coverage', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    rows, _, _ = load_drug_type_data(SA_DDI/'data/drugbank.tab',
                                     SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    channels, source, _ = bio2rdf(args.bio2rdf)
    coverage_report = read_json(args.coverage)
    if source['files'] != coverage_report['sources']['bio2rdf']['files']:
        raise ValueError('Mechanism source differs from the P8.1 and P8.2 audit')
    profiles = {role: channels[f'bio2rdf_{role}']['profiles'] for role in ('target', 'enzyme')}
    fingerprints, sizes = chemistry(drug_ids(rows))
    args.out.mkdir(parents=True, exist_ok=True)
    output = dict(source=source, k=K,
                  neighbor_rule='Training pairs with the same known partner in the opposite endpoint, preserving cold-drug role. '
                                'Similarity weighted with fractional expectation at a boundary tie.',
                  mechanism_rule='Only positive Jaccard is eligible; joint score is (Morgan + mean Jaccard across co-annotated roles)/2, '
                                 'on candidates positive in at least one role. Missing Bio2RDF roles are excluded from the mean.',
                  random_rule='Expected vote under uniform degree-matched neighbor sampling within the same partner and role, '
                              'retaining the weight mass per role-specific degree (degree pair for joint).',
                  fallback='If no mechanism neighbor, use A. If no positive Morgan neighbor, use same-partner role prior when '
                           'available, otherwise global training prior.',
                  metrics='Observed-event macro averages on each identical cohort. Individual percentile intervals based on '
                          '1,000 paired unseen-drug resamples; all individual test rows weighted equally in point estimates.',
                  strong_subset={'jaccard_minimum': STRONG_JACCARD, 'shared_annotations_minimum': STRONG_SHARED},
                  splits={})
    for split in (0, 1):
        subsets, audit_source = split_single_cold_drug_types(rows, split)
        recorded = read_json(args.formal/f'seed-{split}/split.json')
        if audit_split(subsets, audit_source) != recorded or recorded['row_index_sha256'] != coverage_report['splits'][str(split)]['row_hashes']:
            raise ValueError(f'Split {split} differs from the locked split')
        train, _, test = subsets
        frame, _ = group_test_drugs(train, test, fingerprints, sizes)
        frame = frame.loc[frame.group.eq('G3')].reset_index(drop=True)
        probs, effective, alternatives, partner, strong, candidate_counts = retrieve(frame, train, fingerprints, profiles)
        labels = test.loc[frame.row, 'Y'].to_numpy(dtype=np.int64, copy=True)
        results = evaluate(frame, labels, probs, effective, alternatives, partner, strong, candidate_counts, 8310+split)
        output['splits'][split] = dict(row_hashes=recorded['row_index_sha256'], **results)
        np.savez_compressed(args.out/f'split-{split}.npz', row=frame.row.to_numpy(), y=labels,
                            drug=frame.drug.to_numpy(dtype=str), partner=frame.partner.to_numpy(dtype=str),
                            role=frame.cold_role.to_numpy(dtype=str), exact_partner_role=partner,
                            strong_mechanism=strong, **probs, **{f'effective_{m}': mask for m, mask in effective.items()})
        print(f'Split {split}: {len(frame)} G3 pairs, {frame.drug.nunique()} drugs', flush=True)
    write_json(args.out/'summary.json', output)


if __name__ == '__main__':
    main()

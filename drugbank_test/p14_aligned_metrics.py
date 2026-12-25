"""Frozen-prediction comparisons and drug-cluster intervals for P1.4."""

import numpy as np
import torch

from p1_group_metrics import N_CLASSES, interval


METRIC_NAMES = ('macro_f1', 'macro_ap', 'accuracy', 'true_probability')


def ranking_data(labels, probabilities, events):
    rankings = []
    for event in events:
        scores = probabilities[:, event]
        order = np.argsort(-scores, kind='stable')
        ranked_scores = scores[order]
        positive = order[labels[order] == event]
        positive_scores = scores[positive]
        # Tied scores enter together. Thresholds without positives do not
        # contribute to the weighted precision-recall sum.
        thresholds = np.flatnonzero(np.r_[positive_scores[:-1] != positive_scores[1:], True])
        ends = np.searchsorted(-ranked_scores, -positive_scores[thresholds], side='right') - 1
        rankings.append((order[:ends[-1]+1], ends, positive, thresholds))
    return rankings


def metric_draws(labels, prob, cluster_indices, cluster_weights, events, event_target, device):
    rankings = [[torch.as_tensor(item, device=device) for item in ranking]
                for ranking in ranking_data(labels, prob, events)]
    truth = torch.as_tensor(labels, device=device)
    pred = torch.as_tensor(prob.argmax(axis=1), device=device)
    cluster = torch.as_tensor(cluster_indices, device=device)
    true_probability = torch.as_tensor(prob[np.arange(len(labels)), labels], device=device, dtype=torch.float32)
    target = torch.as_tensor(event_target, device=device, dtype=torch.float32) if event_target is not None else None
    events = torch.as_tensor(events, device=device)
    tiny = torch.finfo(torch.float32).tiny
    output = []
    for weights in torch.as_tensor(cluster_weights, device=device, dtype=torch.float32).split(64):
        batch_size = len(weights)
        row_weights = weights.index_select(1, cluster)
        truth_indices = truth.expand(batch_size, -1)
        totals = row_weights.new_zeros((batch_size, N_CLASSES)).scatter_add_(1, truth_indices, row_weights)
        if target is not None:
            multiplier = target / totals.clamp_min(tiny)
            row_weights *= multiplier.gather(1, truth_indices)
            totals = target[None, :].expand(batch_size, -1)
        correct_mass = row_weights * (truth == pred)
        prediction_totals = row_weights.new_zeros((batch_size, N_CLASSES)).scatter_add_(
            1, pred.expand(batch_size, -1), row_weights)
        true_positives = row_weights.new_zeros((batch_size, N_CLASSES)).scatter_add_(
            1, truth_indices, correct_mass)
        f1 = 2*true_positives / (totals+prediction_totals).clamp_min(tiny)
        macro_ap = row_weights.new_zeros(batch_size)
        for order, ends, positives, positive_thresholds in rankings:
            ranked_mass = row_weights.index_select(1, order).cumsum(1).index_select(1, ends)
            positive_mass = row_weights.index_select(1, positives).cumsum(1).index_select(1, positive_thresholds)
            increments = torch.diff(positive_mass, dim=1, prepend=positive_mass.new_zeros((batch_size, 1)))
            precision = positive_mass / ranked_mass.clamp_min(tiny)
            macro_ap += (precision*increments).sum(dim=1) / positive_mass[:, -1].clamp_min(tiny)
        mass = row_weights.sum(dim=1)
        results = torch.stack((f1.index_select(1, events).mean(dim=1), macro_ap/len(events),
                               correct_mass.sum(dim=1)/mass,
                               (row_weights*true_probability).sum(dim=1)/mass), dim=1)
        output.append(results.cpu().numpy().astype(float))
    return np.concatenate(output)


def match_ids(cohorts):
    identifiers = []
    for cohort in cohorts:
        if cohort.match_id.isna().any():
            raise ValueError('Matched comparisons require match_id for every row')
        pairs = cohort[['match_id', 'drug']].drop_duplicates()
        if not pairs.match_id.is_unique or not pairs.drug.is_unique:
            raise ValueError('Each matched cohort must contain exactly one distinct drug per match')
        identifiers.append(np.sort(pairs.match_id.to_numpy()))
    np.testing.assert_array_equal(*identifiers)
    return identifiers[0]


def paired_group_changes(frame, first, second, seed, replicates=1000):
    """Estimate first-minus-second performance on identical rows in each group."""
    rng = np.random.default_rng(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    result = {}
    for group, ids in frame.groupby('group').indices.items():
        part = frame.iloc[ids]
        labels = part.event.to_numpy(copy=True)
        drugs, cluster = np.unique(part.drug, return_inverse=True)
        weights = np.vstack((np.ones(len(drugs)), rng.exponential(size=(replicates, len(drugs)))))
        shared = dict(cluster_indices=cluster, cluster_weights=weights, events=np.unique(labels),
                      event_target=None, device=device)
        change = metric_draws(labels, first[ids], **shared) - metric_draws(labels, second[ids], **shared)
        result[group] = {name: interval(change[0, i], change[1:, i]) for i, name in enumerate(METRIC_NAMES)}
    return result


def compare_groups(frame, prob, left, right, seed, *, matched=False, standardize_events=False, replicates=1000):
    """Compare two disjoint drug cohorts, using a fixed set of shared DDI events."""
    prob = np.asarray(prob)
    labels = frame.event.to_numpy()
    if prob.shape != (len(frame), N_CLASSES) or not np.isfinite(prob).all():
        raise ValueError('Expected a finite 86-class probability vector for each row')
    if labels.dtype.kind not in 'iu' or np.any((labels < 0) | (labels >= N_CLASSES)):
        raise ValueError('Expected 0-based DDI events')
    if left == right or replicates < 1:
        raise ValueError('Comparison requires distinct groups and positive replicate count')
    rng = np.random.default_rng(seed)
    groups = (left, right)
    row_indices = [np.flatnonzero(frame.group.eq(group).to_numpy()) for group in groups]
    original = [frame.iloc[indices] for indices in row_indices]
    for cohort in original:
        if cohort.drug.isna().any():
            raise ValueError('Missing unseen drug ID')
    if set(original[0].drug) & set(original[1].drug):
        raise ValueError('The two cohorts must have disjoint unseen drugs')
    common = np.intersect1d(labels[row_indices[0]], labels[row_indices[1]])
    saved = dict(left=left, right=right, matched=matched, standardize_events=standardize_events,
                 common_event_count=len(common), common_event_ids=(common+1).tolist(),
                 bootstrap=dict(replicates=replicates, distribution='Exponential(1)',
                                unit='matched drug pair' if matched else 'unseen drug within group'),
                 cohorts={}, metrics={})
    if not len(common):
        saved['cohorts'] = {
            group: dict(rows=len(cohort), drugs=int(cohort.drug.nunique()))
            for group, cohort in zip(groups, original)}
        return saved

    if matched:
        ordered_matches = match_ids(original)
        shared_weights = np.vstack((np.ones(len(ordered_matches)),
                                    rng.exponential(size=(replicates, len(ordered_matches)))))
    event_target = None
    if standardize_events:
        row_indices = [indices[np.isin(labels[indices], common)] for indices in row_indices]
        event_target = np.bincount(labels[np.concatenate(row_indices)], minlength=N_CLASSES).astype(float)
        event_target /= event_target.sum()
        saved['event_target'] = {str(event+1): float(event_target[event]) for event in common}
        saved['metric_scope'] = 'All metrics restricted to shared true events, with fixed pooled event proportions.'
    else:
        saved['metric_scope'] = ('Macro-F1 and Macro-AP average over shared events, with all cohort rows '
                                 'retained for false positives and AP ranking. Accuracy and mean true-event '
                                 'probability use all cohort rows.')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    draws = []
    for group, indices, initial_cohort in zip(groups, row_indices, original):
        cohort = frame.iloc[indices]
        drugs, inverse = np.unique(cohort.drug, return_inverse=True)
        if matched:
            inverse = np.searchsorted(ordered_matches, cohort.match_id.to_numpy())
            weights = shared_weights
        else:
            weights = np.vstack((np.ones(len(drugs)), rng.exponential(size=(replicates, len(drugs)))))
        initial_drugs = initial_cohort.drug.nunique()
        per_drug = cohort.drop_duplicates('drug')
        saved['cohorts'][group] = dict(rows=len(indices), drugs=len(drugs), rows_before_event_filter=len(initial_cohort),
                                       drugs_before_event_filter=int(initial_drugs),
                                       median_heavy_atoms=float(per_drug.heavy_atoms.median()),
                                       median_fragment_types=float(per_drug.fragment_types.median()),
                                       median_train_event_support=float(cohort.train_event_support.median()))
        draws.append(metric_draws(labels[indices], prob[indices], inverse, weights, common, event_target, device))
    for name, first, second in zip(METRIC_NAMES, draws[0].T, draws[1].T):
        difference = first-second
        saved['metrics'][name] = dict(left=interval(first[0], first[1:]),
                                      right=interval(second[0], second[1:]),
                                      difference=interval(difference[0], difference[1:]))
    return saved

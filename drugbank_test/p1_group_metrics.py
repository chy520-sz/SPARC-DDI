"""Evaluate frozen DDI86 predictions by structural group with a drug bootstrap."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_granularity_by_event import metrics as class_metrics


N_CLASSES = 86


def cluster_counts(drug_indices, labels, cluster_count, class_count):
    counts = np.bincount(drug_indices * class_count + labels,
                         minlength=cluster_count * class_count)
    return counts.reshape(cluster_count, class_count).astype(np.float32)


def ap_draws(labels, probabilities, drug_indices, weights):
    """Evaluate weighted AP against a fixed ranking, with ties handled together."""
    result = np.zeros((len(weights), N_CLASSES), dtype=np.float32)
    cluster_count = weights.shape[1]
    for event in np.unique(labels):
        positive = labels == event
        scores = probabilities[:, event]
        # Only score thresholds with at least one original positive contribute.
        thresholds = np.unique(scores[positive])[::-1]
        buckets = np.searchsorted(-thresholds, -scores)
        included = buckets < len(thresholds)
        all_counts = cluster_counts(drug_indices[included], buckets[included],
                                    cluster_count, len(thresholds))
        positive_counts = cluster_counts(drug_indices[positive], buckets[positive],
                                         cluster_count, len(thresholds))
        positives = weights @ positive_counts
        ranked_mass = (weights @ all_counts).cumsum(axis=1)
        positive_mass = positives.cumsum(axis=1)
        precision = positive_mass / np.maximum(ranked_mass, 1)
        result[:, event] = (precision * positives).sum(axis=1) / np.maximum(positive_mass[:, -1], 1)
    return result


def draw_metrics(labels, probabilities, drug_indices, weights):
    predicted = probabilities.argmax(axis=1)
    correct = labels == predicted
    cluster_count = weights.shape[1]
    totals = weights @ cluster_counts(drug_indices, labels, cluster_count, N_CLASSES)
    predicted_totals = weights @ cluster_counts(drug_indices, predicted, cluster_count, N_CLASSES)
    correct_totals = weights @ cluster_counts(drug_indices[correct], labels[correct],
                                              cluster_count, N_CLASSES)
    values = class_metrics(correct_totals, totals, predicted_totals)
    return dict(support=totals, predicted_totals=predicted_totals, correct=correct_totals,
                recall=values[:, :, 1], f1=values[:, :, 2],
                ap=ap_draws(labels, probabilities, drug_indices, weights))


def interval(point, draws):
    bounds = np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None
    return {'estimate': float(point), 'confidence_interval': bounds}


def describe_macro(draws, classes):
    if not np.any(classes):
        return None
    return {name: interval(avg[0], avg[1:])
            for name, values in [('macro_f1', draws['f1']), ('macro_ap', draws['ap'])]
            if len(avg := values[:, classes].mean(axis=1, dtype=np.float64))}


def describe_recall(group, draws):
    rows = []
    positive = draws['support'] > 0
    for event in range(N_CLASSES):
        support = int(draws['support'][0, event])
        valid = positive[1:, event]
        values = draws['recall'][1:, event][valid]
        bounds = np.quantile(values, [0.025, 0.975]).tolist() if len(values) else [None, None]
        rows.append(dict(group=group, event=event+1, support=support,
                         predicted=int(draws['predicted_totals'][0, event]),
                         recall=float(draws['recall'][0, event]) if support else None,
                         recall_lo=bounds[0], recall_hi=bounds[1], defined_replicates=int(valid.sum())))
    return rows


def evaluate(groups, probabilities, labels, out, seed, *, replicates=1000):
    """Write P1 grouped estimates for one existing model/split and return the summary."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if labels.shape != (len(groups),) or probabilities.shape != (len(groups), N_CLASSES):
        raise ValueError('Group, label, and probability rows must match')
    if labels.dtype.kind not in 'iu' or np.any((labels < 0) | (labels >= N_CLASSES)):
        raise ValueError('Expected zero-based integer DDI labels in 0–85')
    if not np.isfinite(probabilities).all() or groups.group.isna().any():
        raise ValueError('Missing group assignment or invalid prediction')
    if replicates < 1:
        raise ValueError('At least one bootstrap replicate is required')

    rng = np.random.default_rng(8049 + seed)
    summary, saved_draws, recalls = {}, {}, []
    for group, row_ids in groups.groupby('group', sort=True).indices.items():
        cohort = groups.iloc[row_ids]
        if group == 'double_cold':
            # A double-cold pair has no unique held-out endpoint. Report point estimates only.
            drug_ids = None
            inverse = np.zeros(len(cohort), dtype=int)
            cluster_count = 1
        else:
            if cohort.drug.isna().any():
                raise ValueError(f'Missing unseen drug ID in group {group}')
            drug_ids, inverse = np.unique(cohort.drug, return_inverse=True)
            cluster_count = len(drug_ids)
        cluster_samples = rng.multinomial(
            cluster_count, np.full(cluster_count, 1 / cluster_count), size=replicates
        ) if cluster_count > 1 else np.empty((0, cluster_count))
        weights = np.vstack([np.ones(cluster_count), cluster_samples]).astype(np.float32)
        draws = draw_metrics(labels[row_ids], probabilities[row_ids], inverse, weights)
        saved_draws[group] = draws
        support = draws['support'][0] > 0
        if drug_ids is None:
            complexity = {}
        else:
            per_drug = cohort.drop_duplicates('drug')
            complexity = {name: float(per_drug[name].dropna().median())
                          for name in ('fragment_types', 'heavy_atoms') if per_drug[name].notna().any()}
        summary[group] = dict(
            test_rows=len(cohort), unseen_drugs=cluster_count if drug_ids is not None else None,
            true_label_classes=int(support.sum()), true_label_ids=(np.flatnonzero(support)+1).tolist(),
            bootstraps=len(cluster_samples), drug_medians=complexity,
            supported=describe_macro(draws, support),
            all_86=describe_macro(draws, np.ones(N_CLASSES, dtype=bool)),
        )
        if 'train_event_support' in cohort and cohort.train_event_support.notna().any():
            summary[group]['median_train_event_support_by_pair'] = float(cohort.train_event_support.median())
        recalls.extend(describe_recall(group, draws))

    comparison = None
    if 'G1' in saved_draws and 'G2' in saved_draws:
        first, second = saved_draws['G1'], saved_draws['G2']
        common = (first['support'][0] > 0) & (second['support'][0] > 0)
        if np.any(common):
            comparisons = {}
            size = min(len(first['f1']), len(second['f1']))
            for name, key in [('macro_f1', 'f1'), ('macro_ap', 'ap')]:
                delta = (first[key][:size, common].mean(axis=1, dtype=np.float64)
                         - second[key][:size, common].mean(axis=1, dtype=np.float64))
                comparisons[name] = interval(delta[0], delta[1:])
            comparison = dict(direction='G1 minus G2', common_label_count=int(common.sum()),
                              common_label_ids=(np.flatnonzero(common)+1).tolist(),
                              G1_common=describe_macro(first, common), G2_common=describe_macro(second, common),
                              differences=comparisons, bootstrap='independent drug resampling within each group')

    output = dict(groups=summary, G1_G2_common=comparison, requested_bootstraps=replicates,
                  notes='Drug clusters are weighted equally in selection, with all of their rows retained. '
                        'Macro averages keep the original class universe fixed and score classes with no '
                        'positive examples as zero. Per-class recall intervals use positive-support draws only.')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/f'group_metrics-{seed}.json').write_text(json.dumps(output, indent=2, allow_nan=False), encoding='utf8')
    pd.DataFrame(recalls).to_csv(out/f'group_recall-{seed}.csv', index=False)
    return output

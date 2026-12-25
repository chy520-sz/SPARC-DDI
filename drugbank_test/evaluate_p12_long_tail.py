"""Compare matched DDI86 loss experiments using full cold-start prediction archives."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, recall_score

from audit_cross_model_chemical import ARCHIVES, chemistry, drug_ids, group_test_drugs, load_frozen
from audit_ddi86_limitations import FORMAL
from audit_p42_repeat import read_json
from p14_aligned_metrics import METRIC_NAMES, metric_draws
from p1_group_metrics import cluster_counts, interval
from p8_mechanism_sources import fingerprint
from train_ddi86 import NUM_RELATIONS, SA_DDI, TRAINING_LOSSES, audit_split, write_json


CLASSES = np.arange(NUM_RELATIONS)
BUDGET_FIELDS = ('seeds', 'epochs', 'patience', 'batch_size', 'evaluation_batch_size', 'lr',
                 'weight_decay', 'graphs', 'sa_ddi_dir', 'split_source_sha256')
P12_LOSSES = ('ce', 'focal', 'class-balanced', 'balanced-softmax', 'tfl')


def completed_arms(root, selected, reference_root=None):
    arms, budget = {}, None
    for arm in selected:
        arm_root = root/arm
        if not arm_root.exists() and reference_root is not None:
            arm_root = reference_root/arm
        completed = sorted(arm_root.glob('run-*/summary.json'))
        if len(completed) != 1:
            raise ValueError(f'Expected one completed {arm} run at {arm_root}, found {len(completed)}')
        folder = completed[0].parent
        config = read_json(folder/'config.json')
        seeds = config['seeds']
        if config['training_loss'] != arm or config['smoke_test'] or not seeds or set(seeds) - {0, 1}:
            raise ValueError(f'Unexpected training configuration for {arm}')
        if arm == 'tfl' and config['tfl_tail'] != 'cumulative':
            raise ValueError('The primary TFL arm must use the paper cumulative-frequency rule')
        policy = {key: config[key] for key in BUDGET_FIELDS}
        if budget is None:
            budget = policy
        elif budget != policy:
            raise ValueError(f'Training budget mismatch for {arm}')
        arms[arm] = folder
    return arms, budget


def verify_scores(folder, rows, stage):
    probabilities = load_frozen(folder/f'{stage}-scores.npz', rows)
    metrics = read_json(folder/'metrics.json')[stage]
    score = f1_score(rows.Y, probabilities.argmax(1), labels=CLASSES, average='macro', zero_division=0)
    np.testing.assert_allclose(score, metrics['F1'], atol=1e-9, rtol=0)
    return probabilities, metrics


def bootstrap_groups(frame, probabilities, counts, seed, replicates, device):
    labels = frame.event.to_numpy(copy=True)
    _, cluster = np.unique(frame.drug, return_inverse=True)
    n_drugs = int(cluster.max() + 1)
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(n_drugs), rng.exponential(size=(replicates, n_drugs))])
    support = cluster_counts(cluster, labels, n_drugs, NUM_RELATIONS)
    total = weights @ support
    low, high = np.quantile(counts, [.25, .75])
    tail = counts <= low
    tail_at_least_three_drugs = tail & ((support > 0).sum(0) >= 3)
    g3 = frame.group.eq('G3').to_numpy()
    g3_labels = labels[g3]
    g3_classes = np.unique(g3_labels)
    info = dict(test_rows=len(frame), cold_drugs=n_drugs, G3_rows=int(g3.sum()), G3_classes=len(g3_classes),
                tail_type_ids=(CLASSES[tail] + 1).tolist(), head_type_ids=(CLASSES[counts >= high]+1).tolist(),
                tail_types_with_at_least_three_drugs=(CLASSES[tail_at_least_three_drugs] + 1).tolist(),
                tail_test_rows=int(tail[labels].sum()), head_test_rows=int((counts[labels] >= high).sum()))
    by_arm = {}
    for arm, p in probabilities.items():
        draws = metric_draws(labels, p, cluster, weights, CLASSES, None, device)
        draws_g3 = metric_draws(g3_labels, p[g3], cluster[g3], weights, g3_classes, None, device)
        prediction = p.argmax(1)
        correct = prediction == labels
        true_positive = weights @ cluster_counts(cluster[correct], labels[correct], n_drugs, NUM_RELATIONS)
        predicted_total = weights @ cluster_counts(cluster, prediction, n_drugs, NUM_RELATIONS)
        recall = true_positive / total
        precision = np.divide(true_positive, predicted_total, out=np.zeros_like(true_positive),
                              where=predicted_total > 0)
        f1 = 2 * true_positive / (total + predicted_total)
        by_arm[arm] = {**dict(zip(METRIC_NAMES, draws.T)),
                       'tail_recall': recall[:, tail].mean(1), 'tail_precision': precision[:, tail].mean(1),
                       'tail_macro_f1': f1[:, tail].mean(1),
                       'head_recall': recall[:, counts >= high].mean(1),
                       'G3_macro_f1': draws_g3[:, 0], 'G3_macro_ap': draws_g3[:, 1]}
        if tail_at_least_three_drugs.any():
            by_arm[arm]['tail_recall_at_least_three_drugs'] = recall[:, tail_at_least_three_drugs].mean(1)
    return info, by_arm


def select_blend(labels, counts, ce, effective_focal):
    """Pick a blend on validation tail F1 while retaining CE overall F1 and head recall."""
    tail = CLASSES[counts <= np.quantile(counts, .25)]
    head = CLASSES[counts >= np.quantile(counts, .75)]
    settings = dict(average='macro', zero_division=0)
    trial = []
    for weight in np.linspace(0, 1, 11):
        pred = ((1-weight)*ce + weight*effective_focal).argmax(1)
        trial.append(dict(weight=float(weight),
                          macro_f1=f1_score(labels, pred, labels=CLASSES, **settings),
                          tail_macro_f1=f1_score(labels, pred, labels=tail, **settings),
                          tail_recall=recall_score(labels, pred, labels=tail, **settings),
                          head_recall=recall_score(labels, pred, labels=head, **settings)))
    baseline = trial[0]
    eligible = [item for item in trial if item['macro_f1'] >= baseline['macro_f1']
                and item['head_recall'] >= baseline['head_recall']]
    best = max(eligible, key=lambda item: (item['tail_macro_f1'], -item['weight']))
    return best, trial


def summarize(root, replicates, selected, reference_root=None, blend_effective_focal=False):
    arms, budget = completed_arms(root, selected, reference_root)
    sys.path.insert(0, budget['sa_ddi_dir'])
    from dataset import load_drug_type_data, split_single_cold_drug_types

    data_root = Path(budget['sa_ddi_dir'])
    raw = data_root/'data/drugbank.tab'
    rows, _, _ = load_drug_type_data(raw, data_root/'data/preprocessed/drugbank/drug_data.pkl')
    fingerprints, sizes = chemistry(drug_ids(rows))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output = dict(budget=budget, source_data=fingerprint(raw), replicates=replicates,
                  runs={arm: str(run.resolve()) for arm, run in arms.items()}, splits={})
    table = []
    for seed in budget['seeds']:
        split, source = split_single_cold_drug_types(rows, seed)
        train, validation, test = split
        audit = audit_split(split, source)
        if audit != read_json(FORMAL/f'seed-{seed}/split.json'):
            raise ValueError(f'Cold split {seed} differs from the historical lock')
        frame, _ = group_test_drugs(train, test, fingerprints, sizes)
        frame['event'] = test.Y.to_numpy()
        counts = np.bincount(train.Y, minlength=NUM_RELATIONS)
        probabilities, valid_probs, valid, checks = {}, {}, {}, {}
        for arm, run in arms.items():
            folder = run/f'seed-{seed}'
            if audit != read_json(folder/'split.json'):
                raise ValueError(f'{arm} split {seed} differs from its lock')
            objective = read_json(folder/'training-loss.json')
            if objective['name'] != arm or objective['class_counts'] != counts.tolist():
                raise ValueError(f'{arm} was fit with a different loss or class prior')
            valid_probs[arm], valid_metrics = verify_scores(folder, validation, 'validation')
            probabilities[arm], archived_test = verify_scores(folder, test, 'test')
            actual_epochs = len((folder/'history.jsonl').read_text(encoding='utf8').splitlines())
            frequency = read_json(folder/'frequency-recall.json')
            valid[arm] = dict(macro_f1=valid_metrics['F1'], tail_recall=frequency['validation']['tail']['macro_recall'],
                              head_recall=frequency['validation']['head']['macro_recall'])
            checks[arm] = dict(epochs=actual_epochs, best_epoch=read_json(folder/'metrics.json')['best_epoch'],
                               checkpoint=fingerprint(folder/'best.pt'), expected=archived_test,
                               test_tail_recall=frequency['test']['tail']['macro_recall'])
        if len({info['epochs'] for info in checks.values()}) != 1:
            raise ValueError(f'Expected equal actual training exposure for seed {seed}')
        if blend_effective_focal:
            best, trials = select_blend(validation.Y.to_numpy(), counts, valid_probs['ce'],
                                        valid_probs['effective-focal'])
            weight = best['weight']
            probabilities['blend'] = (1-weight)*probabilities['ce'] + weight*probabilities['effective-focal']
        info, draws = bootstrap_groups(frame, probabilities, counts, 8071+seed, replicates, device)
        result = dict(cohort=info, arms={})
        for candidate, reference, key in (('tfl', 'focal', 'tfl_minus_focal'),
                                          ('effective-focal', 'tfl', 'effective_focal_minus_tfl')):
            if {candidate, reference} <= draws.keys():
                incremental = {name: values - draws[reference][name] for name, values in draws[candidate].items()}
                result[key] = {name: interval(diff[0], diff[1:]) for name, diff in incremental.items()}
        for arm, values in draws.items():
            estimate = {name: float(d[0]) for name, d in values.items()}
            deltas = {name: d - draws['ce'][name] for name, d in values.items()}
            versus_ce = {name: interval(diff[0], diff[1:]) for name, diff in deltas.items()}
            if arm == 'blend':
                table.append(dict(split=seed, loss=arm, validation_macro_f1=best['macro_f1'], **estimate))
                result['validation_selected_blend'] = dict(validation=best, grid=trials, test=estimate,
                                                           test_difference_vs_ce=versus_ce)
                continue
            np.testing.assert_allclose(values['macro_f1'][0], checks[arm]['expected']['F1'], atol=1e-6)
            np.testing.assert_allclose(values['tail_recall'][0], checks[arm]['test_tail_recall'], atol=1e-6)
            table.append(dict(split=seed, loss=arm, validation_macro_f1=valid[arm]['macro_f1'], **estimate))
            result['arms'][arm] = dict(validation=valid[arm], test=estimate, test_difference_vs_ce=versus_ce,
                                       epochs=checks[arm]['epochs'], best_epoch=checks[arm]['best_epoch'],
                                       checkpoint=checks[arm]['checkpoint'])
        output['splits'][seed] = result
        print(f'Summarized all {len(arms)} losses for seed {seed}', flush=True)
    output['validation_mean_macro_f1'] = {arm: float(np.mean([
        run['arms'][arm]['validation']['macro_f1'] for run in output['splits'].values()])) for arm in arms}
    write_json(root/'comparison.json', output)
    pd.DataFrame(table).to_csv(root/'comparison.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ARCHIVES/'p12-long-tail/full-data-2e')
    parser.add_argument('--reference-root', type=Path, help='Read comparator arms missing in the output root here.')
    parser.add_argument('--replicates', type=int, default=1000)
    parser.add_argument('--arms', nargs='+', choices=TRAINING_LOSSES, default=P12_LOSSES)
    parser.add_argument('--blend-effective-focal', action='store_true',
                        help='Evaluate a validation-selected CE/effective-focal probability blend.')
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error('--replicates must be positive')
    if 'ce' not in args.arms or len(args.arms) < 2 or len(set(args.arms)) != len(args.arms):
        parser.error('--arms requires CE and at least one distinct comparison arm')
    if args.blend_effective_focal and 'effective-focal' not in args.arms:
        parser.error('--blend-effective-focal requires effective-focal in --arms')
    summarize(args.root, args.replicates, args.arms, args.reference_root, args.blend_effective_focal)

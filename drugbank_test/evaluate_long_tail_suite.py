"""Compare matched 10-epoch DDI86 losses alone and inside two frozen fusion models."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax, xlogy
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids
from audit_p42_repeat import read_json
from audit_ddi86_limitations import FORMAL
from evaluate_nonparametric_ddi86 import ARCHIVE, P10, original_data, p10_fusion
from evaluate_p12_long_tail import BUDGET_FIELDS, CLASSES, completed_arms, select_blend, verify_scores
from evaluate_route2_f1 import (FEATURE_NAMES, StackInputs, Streams, check_probabilities, point_ap,
                                replay_test, save_json)
from p14_aligned_metrics import metric_draws
from p1_group_metrics import cluster_counts, interval
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import NUM_RELATIONS, SA_DDI, audit_split
from train_p10_confirmation import row_hash


HERE = Path(__file__).resolve().parent
OUTPUT = ARCHIVE / 'p14-long-tail-losses'
REFERENCE = ARCHIVE / 'p12-long-tail/full-data-10e-seed0'
P13 = ARCHIVE / 'p13-effective-focal'
ROUTE2 = ARCHIVE / 'route2-f1'
SEED, BOOTSTRAP_SEED, REPLICATES = 0, 8071, 1000
NEW = ('ldam', 'ldam-drw', 'balanced-softmax', 'logit-adjusted')
LOSSES = ('ce', 'tfl', 'effective-focal', *NEW)
ARCHIVED = {
    'ce': REFERENCE / 'ce/run-77f022dedb0e',
    'tfl': REFERENCE / 'tfl/run-2a0a8fc559b8',
    'effective-focal': P13 / 'effective-focal/run-7fbd3f933b3c',
}
README_METRICS = {'ce': (55.90, 60.05), 'tfl': (54.73, 60.89), 'effective-focal': (55.38, 63.43)}
PURE_P10 = ('p10_lookup', 'p10_diffusion_backoff')
FUSION_WEIGHTS = {'target': .75, 'chemical': .85}
RESTORE_TAUS = {'balanced-softmax': 1., 'logit-adjusted': .5}
COUNT_METRICS = ('zero_recall_tail_classes', 'zero_recall_all_classes')


def runs_for(out, only_archived):
    runs = ARCHIVED.copy()
    if not only_archived:
        new, _ = completed_arms(out, NEW)
        runs.update(new)
    budget = {key: read_json(runs['ce'] / 'config.json')[key] for key in BUDGET_FIELDS}
    expected = dict(seeds=[SEED], epochs=10, patience=10, batch_size=128, evaluation_batch_size=512,
                    lr=1e-3, weight_decay=5e-4)
    if any(budget[key] != value for key, value in expected.items()):
        raise ValueError('The archived CE training budget differs from the requested benchmark')
    return runs, budget


def validate_objective(name, parameters, counts):
    if name in ('ldam', 'ldam-drw'):
        margins = 5. * (counts.min() / counts)**.25
        np.testing.assert_allclose((parameters['max_m'], parameters['s']), (5., 1.), atol=0, rtol=0)
        np.testing.assert_allclose(parameters['margins'], margins, atol=2e-14, rtol=0)
    if name == 'ldam-drw':
        if parameters['drw_start_epoch'] != 7 or parameters['drw_beta'] != .99:
            raise ValueError('Unexpected LDAM-DRW schedule')
    if name in ('ldam-drw', 'effective-focal'):
        raw = .01 / -np.expm1(counts * np.log(.99))
        expected = raw / np.average(raw, weights=counts)
        np.testing.assert_allclose(parameters['class_weights'], expected, atol=1e-13, rtol=0)
        np.testing.assert_allclose(np.average(parameters['class_weights'], weights=counts), 1., atol=1e-12, rtol=0)
    if name == 'logit-adjusted':
        if parameters['tau'] != .5:
            raise ValueError('Unexpected logit-adjusted tau')
        np.testing.assert_allclose(parameters['log_prior'], np.log(counts / counts.sum()), atol=1e-6, rtol=0)
    if name == 'balanced-softmax':
        np.testing.assert_allclose(parameters['log_counts'], np.log(counts), atol=1e-6, rtol=0)
    if name == 'tfl' and parameters['tail_rule'] != 'cumulative':
        raise ValueError('The historical TFL arm must use its cumulative-frequency rule')


def load_runs(runs, budget, audit, validation, test, counts):
    test_probs, val_probs, evidence = {}, {}, {}
    split_sha = fingerprint(runs['ce'] / 'seed-0/split.json')['sha256']
    p13 = read_json(P13 / 'comparison.json')['splits']['0']
    required = ('best.pt', 'validation-scores.npz', 'test-scores.npz', 'metrics.json',
                'training-loss.json', 'frequency-recall.json', 'split.json', 'history.jsonl')
    for name, run in runs.items():
        config = read_json(run / 'config.json')
        folder = run / 'seed-0'
        if ({key: config[key] for key in BUDGET_FIELDS} != budget or config['training_loss'] != name
                or config['device'] != 'cuda' or config['smoke_test'] or not config['save_scores']):
            raise ValueError(f'{name} differs from the matched training budget')
        files = {file: fingerprint(folder / file) for file in required}
        if files['split.json']['sha256'] != split_sha or read_json(folder / 'split.json') != audit:
            raise ValueError(f'{name} differs from the seed-0 split lock')
        objective = read_json(folder / 'training-loss.json')
        if (objective['class_counts'] != counts.tolist() or objective['name'] != name
                or objective['validation_loss'] != 'ce'):
            raise ValueError(f'{name} differs from the locked training counts or validation objective')
        validate_objective(name, objective['parameters'], counts)
        with (folder / 'history.jsonl').open(encoding='utf-8') as source:
            history = [json.loads(line) for line in source]
        if [record['epoch'] for record in history] != list(range(1, budget['epochs']+1)):
            raise ValueError(f'{name} did not complete ten epochs')
        if name == 'ldam-drw':
            if [row['drw_active'] for row in history] != [epoch >= 7 for epoch in range(1, 11)]:
                raise ValueError('LDAM-DRW switched on at the wrong epoch')
        val_probs[name], v = verify_scores(folder, validation, 'validation')
        test_probs[name], t = verify_scores(folder, test, 'test')
        metrics = read_json(folder / 'metrics.json')
        best = max(history, key=lambda row: (row['validation']['F1'], -row['validation']['loss']))
        checkpoint = torch.load(folder / 'best.pt', weights_only=True, map_location='cpu')
        if (metrics.get('actual_epochs', len(history)) != 10 or metrics['best_epoch'] != best['epoch']
                or checkpoint['epoch'] != best['epoch'] or checkpoint['class_ids'] != list(range(1, NUM_RELATIONS+1))):
            raise ValueError(f'{name} checkpoint or exposure differs from its archive')
        if name in ARCHIVED:
            values = (round(100*t['F1'], 2), round(100*t['AUPR'], 2))
            if values != README_METRICS[name]:
                raise ValueError(f'{name} differs from the reported README metrics')
            expected = p13['arms'][name]['test']
            np.testing.assert_allclose([t['F1'], t['AUPR']], [expected['macro_f1'], expected['macro_ap']],
                                       atol=2e-6, rtol=0)
        evidence[name] = dict(run_path=str(run.resolve()), actual_epochs=len(history), best_epoch=best['epoch'],
                              validation=v, test=t, loss=objective['parameters'], files=files,
                              config=fingerprint(run / 'config.json'))
    return val_probs, test_probs, evidence, p13


def probability_blends(validation, counts, val_probs, test_probs, historical):
    decisions, scores = {}, {}
    for name in ('effective-focal', *NEW):
        if name not in val_probs:
            continue
        best, grid = select_blend(validation.Y.to_numpy(), counts, val_probs['ce'], val_probs[name])
        if name == 'effective-focal':
            for row, expected in zip(grid, historical['grid'], strict=True):
                np.testing.assert_allclose(list(row.values()), [expected[key] for key in row], atol=1e-12, rtol=0)
            if best != historical['validation']:
                raise ValueError('P13 validation blend selection did not reproduce')
        weight = best['weight']
        key = 'blend_' + name.replace('-', '_')
        scores[key] = (test_probs['ce'] if weight == 0 else test_probs[name] if weight == 1 else
                       (1-weight)*test_probs['ce'] + weight*test_probs[name])
        decisions[key] = dict(arm=name, selected=best, grid=grid)
    return scores, decisions


def p10_plugin(streams, hdn, fusion):
    vote = streams.scores['p10_lookup']
    # On either active route the archived lookup is exactly that route's fixed K=5 vote.
    return p10_fusion(hdn, {'target_knn': vote, 'morgan_knn': vote}, streams.chemical, streams.target, fusion)


def stack_plugin(streams, hdn, family, model):
    features = streams.features.copy()
    names = {name: i for i, name in enumerate(FEATURE_NAMES)}
    vote = streams.scores['p10_lookup']
    for name, values in (
        ('hdn_max_probability', hdn.max(1)),
        ('hdn_entropy', -xlogy(hdn, hdn).sum(1)),
        ('vote_hdn_total_variation', .5*np.abs(vote - hdn).sum(1)),
    ):
        features[:, names[name]] = values
    inputs = Streams(streams.frame, dict(streams.scores, HDN=hdn), features, streams.active,
                     streams.target, streams.chemical)
    return StackInputs(inputs, family).predict(slice(None), model)


def archived_fusion(rows, train, test, splitter):
    split_lock = read_json(P10 / 'split-lock.json')
    source = fingerprint(SA_DDI / 'data/drugbank.tab')
    if source['sha256'] != split_lock['source_data_sha256']:
        raise ValueError('DrugBank source differs from the frozen P10 source')
    mechanism = split_lock['mechanism_files']
    channels, provenance, _ = bio2rdf(Path(mechanism[0]['path']).parent)
    if mechanism != provenance['files']:
        raise ValueError('Bio2RDF differs from the frozen P10 source')
    fusion_path = P10 / 'fusion-lock.json'
    fusion = read_json(fusion_path)
    if {key: fusion[key]['weight'] for key in FUSION_WEIGHTS} != FUSION_WEIGHTS:
        raise ValueError('P10 fusion weights differ from the locked experiment')
    original_train, original_test, _, sources = original_data('seed-0', rows, splitter)
    np.testing.assert_array_equal(original_train.index, train.index)
    np.testing.assert_array_equal(original_test.index, test.index)
    fingerprints, sizes = chemistry(drug_ids(train) | drug_ids(test))
    targets = channels['bio2rdf_target']['profiles']
    streams, archive = replay_test('seed-0', train, test, sources, fingerprints, sizes, targets, fusion)
    original = read_json(ARCHIVE / 'p10-original-two-seeds/summary.json')['seeds']['0']
    if original['epoch'] != 50:
        raise ValueError('Expected the original 50-epoch P10 backbone')
    replay = p10_plugin(streams, streams.scores['HDN'], fusion)
    np.testing.assert_allclose(replay, streams.scores['P10'], atol=1e-7, rtol=0)
    route2 = read_json(ROUTE2 / 'summary.json')
    calibration_path = ROUTE2 / 'calibration.json'
    if route2['calibration'] != fingerprint(calibration_path):
        raise ValueError('Route 2 calibration differs from its published lock')
    calibration = read_json(calibration_path)
    fits = {name: calibration['stacks'][name+'_linear']['raw_fit'] for name in ('meta_stack', 'nonparam_stack')}
    archived_stack = route2['results']['seed-0']['metrics']['all']['metrics']
    y = test.Y.to_numpy()
    nonparam = stack_plugin(streams, streams.scores['HDN'], 'nonparam_stack', fits['nonparam_stack'])
    hybrid = stack_plugin(streams, streams.scores['HDN'], 'meta_stack', fits['meta_stack'])
    for name, score in (('meta_stack_linear', hybrid), ('nonparam_stack_linear', nonparam)):
        accuracy = float(np.mean(y == score.argmax(1)))
        ap = point_ap(y, score, CLASSES)
        np.testing.assert_allclose((accuracy, ap), (archived_stack[name]['accuracy'], archived_stack[name]['macro_ap']),
                                   atol=2e-12, rtol=0)
    provenance = dict(data=source, target_files=mechanism, baseline_scores=archive, fusion=fingerprint(fusion_path),
                      calibration=fingerprint(calibration_path), rechecked_source_scores=[fingerprint(p) for p in sources],
                      inherited_overlap=calibration['overlap']['seed-0'])
    return streams, fusion, fits['meta_stack'], nonparam, provenance


class ColdBootstrap:
    """The P12/P13 resampling rule with class-band metrics from the same draw weights."""

    def __init__(self, frame, labels, counts, device):
        self.y = labels.copy()
        self.device = device
        drugs, self.cluster = np.unique(frame.drug, return_inverse=True)
        self.n = len(drugs)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        self.weights = np.vstack((np.ones(self.n), rng.exponential(size=(REPLICATES, self.n))))
        support = cluster_counts(self.cluster, labels, self.n, NUM_RELATIONS)
        self.support = self.weights @ support
        low, high = np.quantile(counts, [.25, .75])
        self.tail, self.head = counts <= low, counts >= high
        self.covered_tail = self.tail & ((support > 0).sum(0) >= 3)
        self.g3 = frame.group.eq('G3').to_numpy()
        self.g3_events = np.unique(labels[self.g3])
        self.info = dict(test_rows=len(frame), cold_drugs=self.n, tail_test_rows=int(self.tail[labels].sum()),
                         head_test_rows=int(self.head[labels].sum()), G3_rows=int(self.g3.sum()),
                         G3_classes=len(self.g3_events), tail_classes=(CLASSES[self.tail]+1).tolist(),
                         head_classes=(CLASSES[self.head]+1).tolist(),
                         covered_tail_classes=(CLASSES[self.covered_tail]+1).tolist())
        actual = (self.info['test_rows'], self.info['cold_drugs'], len(self.info['tail_classes']),
                  self.info['tail_test_rows'])
        if actual != (37955, 194, 22, 205):
            raise ValueError(f'Unexpected seed-0 cohort support {actual}')

    def assess(self, p):
        y, cluster, weights = self.y, self.cluster, self.weights
        correct = p.argmax(1) == y
        tp = weights @ cluster_counts(cluster[correct], y[correct], self.n, NUM_RELATIONS)
        predicted = weights @ cluster_counts(cluster, p.argmax(1), self.n, NUM_RELATIONS)
        recall = np.divide(tp, self.support, out=np.zeros_like(tp), where=self.support > 0)
        precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
        total = self.support + predicted
        f1 = np.divide(2*tp, total, out=np.zeros_like(tp), where=total > 0)
        overall = metric_draws(y, p, cluster, weights, CLASSES, None, self.device)
        g3 = self.g3
        g3_draw = metric_draws(y[g3], p[g3], cluster[g3], weights, self.g3_events, None, self.device)
        ap, g3_ap = point_ap(y, p, CLASSES), point_ap(y[g3], p[g3], self.g3_events)
        np.testing.assert_allclose(overall[0, :3], (f1[0].mean(), ap, correct.mean()), atol=2e-6, rtol=0)
        np.testing.assert_allclose(g3_draw[0, 1], g3_ap, atol=2e-6, rtol=0)
        overall[0, 1], overall[0, 2], g3_draw[0, 1] = ap, correct.mean(), g3_ap
        return dict(macro_f1=f1.mean(1), macro_ap=overall[:, 1], accuracy=overall[:, 2],
                    tail_macro_recall=recall[:, self.tail].mean(1), tail_macro_precision=precision[:, self.tail].mean(1),
                    tail_macro_f1=f1[:, self.tail].mean(1),
                    tail_recall_at_least_three_drugs=recall[:, self.covered_tail].mean(1),
                    zero_recall_tail_classes=(tp[:, self.tail] == 0).sum(1), zero_recall_all_classes=(tp == 0).sum(1),
                    head_macro_recall=recall[:, self.head].mean(1), head_macro_f1=f1[:, self.head].mean(1),
                    G3_macro_f1=g3_draw[:, 0], G3_macro_ap=g3_draw[:, 1])


def scaled_interval(metric, delta):
    value = delta if metric in COUNT_METRICS else 100*delta
    return interval(value[0], value[1:])


def score_layer(name, bootstrap, scores, references):
    check_probabilities(scores, len(bootstrap.y))
    draws, cache = {}, {}
    for arm, p in scores.items():
        if id(p) not in cache:
            print(f'{name} scoring {arm}', flush=True)
            cache[id(p)] = bootstrap.assess(p)
        draws[arm] = cache[id(p)]
    results = {}
    for arm, metrics in draws.items():
        point = {key: int(value[0]) if key in COUNT_METRICS else float(value[0]) for key, value in metrics.items()}
        paired = {reference: {key: scaled_interval(key, value - draws[reference][key])
                              for key, value in metrics.items()}
                  for reference in references[arm] if reference != arm}
        results[arm] = dict(metrics=point, paired_differences=paired)
    return results


def tables_csv(path, layers):
    fields = ('layer', 'arm', 'reference', 'metric', 'point', 'point_unit', 'difference',
              'confidence_low', 'confidence_high', 'difference_unit')
    pending = path.with_suffix('.pending.csv')
    with pending.open('w', encoding='utf-8', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for layer, results in layers.items():
            for arm, data in results.items():
                for metric, point in data['metrics'].items():
                    is_count = metric in COUNT_METRICS
                    entry = dict(layer=layer, arm=arm, metric=metric, point=point if is_count else 100*point,
                                 point_unit='classes' if is_count else 'percent')
                    if not data['paired_differences']:
                        writer.writerow(entry)
                    for reference, intervals in data['paired_differences'].items():
                        ci = intervals[metric]
                        low, high = ci['confidence_interval']
                        writer.writerow(dict(**entry, reference=reference, difference=ci['estimate'],
                                             confidence_low=low, confidence_high=high,
                                             difference_unit='classes' if is_count else 'percentage points'))
    pending.replace(path)


def run(out, audit_only):
    start = perf_counter()
    runs, budget = runs_for(out, audit_only)
    data = Path(budget['sa_ddi_dir'])
    sys.path.insert(0, str(data))
    sys.path.insert(0, str(HERE))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    import train_ddi86

    if Path(train_ddi86.__file__).resolve().parent != HERE:
        raise ImportError('Expected the local train_ddi86 implementation')
    if fingerprint(data / 'dataset.py')['sha256'] != budget['split_source_sha256']:
        raise ValueError('Current split source differs from the archived training budget')
    source_file = data / 'data/drugbank.tab'
    rows, _, _ = load_drug_type_data(source_file, data / 'data/preprocessed/drugbank/drug_data.pkl')
    parts, original = split_single_cold_drug_types(rows, SEED)
    train, validation, test = parts
    audit = audit_split(parts, original)
    if audit != read_json(FORMAL / 'seed-0/split.json'):
        raise ValueError('Seed 0 differs from the historical single-cold cohort')
    counts = np.bincount(train.Y, minlength=NUM_RELATIONS)
    val_probs, standalone, runs_evidence, p13 = load_runs(runs, budget, audit, validation, test, counts)
    blends, blend_choices = probability_blends(validation, counts, val_probs, standalone, p13['validation_selected_blend'])
    print('Verified training budgets, labels, archive metrics and P13 validation blend', flush=True)
    streams, fusion, meta_fit, nonparam, provenance = archived_fusion(rows, train, test, split_single_cold_drug_types)
    print('Verified original P10 scores and locked Route 2 linear stackers', flush=True)
    if audit_only:
        return
    print(f'Evaluating {len(test):,} test rows with {REPLICATES:,} shared cold-drug draws', flush=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    bootstrap = ColdBootstrap(streams.frame, test.Y.to_numpy(), counts, device)

    layer_a = dict(standalone, **blends)
    refs_a = {name: ('ce', 'effective-focal') if name in NEW or name in blends else ('ce',) for name in layer_a}
    refs_a['ldam-drw'] += ('ldam',)
    a = score_layer('A', bootstrap, layer_a, refs_a)
    for name in LOSSES:
        archived = runs_evidence[name]['test']
        p = a[name]['metrics']
        np.testing.assert_allclose((p['macro_f1'], p['macro_ap'], p['accuracy']),
                                   (archived['F1'], archived['AUPR'], archived['Accuracy']), atol=2e-6, rtol=0)
        tail = read_json(runs[name] / 'seed-0/frequency-recall.json')['test']['tail']['macro_recall']
        np.testing.assert_allclose(p['tail_macro_recall'], tail, atol=2e-12, rtol=0)
    p13_result = p13['validation_selected_blend']['test']
    np.testing.assert_allclose([a['blend_effective_focal']['metrics'][key] for key in ('macro_f1', 'macro_ap')],
                               [p13_result[key] for key in ('macro_f1', 'macro_ap')], atol=2e-6, rtol=0)

    layer_b = {f'P10[{name}]': p10_plugin(streams, p, fusion) for name, p in standalone.items()}
    layer_b['P10[50e-archived-CE]'] = streams.scores['P10']
    log_prior = np.log(counts / counts.sum())
    for name, tau in RESTORE_TAUS.items():
        restored = softmax(np.log(standalone[name].astype(float) + 1e-12) + tau * log_prior, axis=1)
        layer_b[f'P10[{name}+prior]'] = p10_plugin(streams, restored, fusion)
    layer_b.update({name: streams.scores[name] for name in PURE_P10})
    refs_b = {name: ('P10[ce]', *PURE_P10) for name in layer_b}
    for name in RESTORE_TAUS:
        refs_b[f'P10[{name}+prior]'] += (f'P10[{name}]',)
    b = score_layer('B', bootstrap, layer_b, refs_b)
    del layer_b

    layer_c = {f'MetaStack[{name}]': stack_plugin(streams, p, 'meta_stack', meta_fit) for name, p in standalone.items()}
    layer_c['nonparam_stack_linear'] = nonparam
    c = score_layer('C', bootstrap, layer_c, {name: ('MetaStack[ce]', 'nonparam_stack_linear') for name in layer_c})
    layers = dict(standalone=a, p10=b, meta_stack=c)
    csv_path = out / 'comparison.csv'
    tables_csv(csv_path, layers)
    notes = (
        'Overall and tail average over fixed classes. G3 macro metrics average the events observed within G3.',
        'The same cold-drug exponential weights are shared across all arms and layers. With strictly positive weights, '
        'the classes with exactly zero recall stay zero in every draw, giving point-width intervals for class counts.',
        'All blends were selected on frozen warm validation using the original P13 constraints. '
        'No Stage 2 fusion weights or gate coefficients were refit.',
        'P10 and the Route 2 calibration retain the upstream historical overlap documented in the Route 2 archive.',
    )
    summary = dict(seed=SEED, budget=budget, class_counts=counts.tolist(), cohort=bootstrap.info,
                   row_index_sha256=audit['row_index_sha256'], test_row_sha256=row_hash(test),
                   bootstrap=dict(seed=BOOTSTRAP_SEED, draws=REPLICATES, unit='cold drug', device=device),
                   runs=runs_evidence, blends=blend_choices, p10_fusion_weights=FUSION_WEIGHTS,
                   posterior_restore=dict(tau=RESTORE_TAUS, eps=1e-12, prior='seed-0 training counts'),
                   frozen=provenance, layers=layers, notes=notes, comparison=fingerprint(csv_path),
                   code=[fingerprint(HERE / name) for name in (Path(__file__).name, 'train_ddi86.py',
                         'evaluate_p12_long_tail.py', 'evaluate_route2_f1.py', 'evaluate_nonparametric_ddi86.py',
                         'p14_aligned_metrics.py', 'p1_group_metrics.py')],
                   seconds=perf_counter()-start)
    save_json(out / 'summary.json', summary)
    print(f'Saved {out / "summary.json"} and {csv_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--audit-only', action='store_true', help='Check archived comparator inputs and frozen fusion.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.out.resolve(), args.audit_only)


if __name__ == '__main__':
    main()

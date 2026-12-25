"""Compare full-budget long-tail backbones and frozen fusions on three DDI86 splits."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids
from audit_p42_repeat import read_json
from evaluate_long_tail_suite import (COUNT_METRICS, FUSION_WEIGHTS, ColdBootstrap, p10_plugin,
                                     stack_plugin, validate_objective)
from evaluate_nonparametric_ddi86 import ARCHIVE, FROZEN, P10
from evaluate_open_set_screening import REPLICATES, SEEDS, mean_metrics
from evaluate_p12_long_tail import BUDGET_FIELDS, CLASSES, select_blend, verify_scores
from evaluate_route2_f1 import check_probabilities, point_ap, replay_test, save_json
from p1_group_metrics import cluster_counts, interval
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import NUM_RELATIONS, SA_DDI, audit_split, effective_number_weights


HERE = Path(__file__).resolve().parent
ROOT = ARCHIVE / 'long-tail-three-seeds-50e'
OUT = ROOT / 'stage2'
LOSSES = ('effective-focal', 'logit-adjusted', 'ldam-drw')
BACKBONES = ('ce', *LOSSES)
P10_REFS = ('target_then_morgan_knn', 'p10_lookup', 'p10_diffusion_backoff')
P10_CONTRASTS = ('P10[ce]', 'target_then_morgan_knn', 'p10_diffusion_backoff')
META_CONTRASTS = ('MetaStack[ce]', 'nonparam_stack_linear')
BUDGET = dict(epochs=50, patience=10, batch_size=128, evaluation_batch_size=512,
              lr=1e-3, weight_decay=5e-4)
FILES = ('best.pt', 'validation-scores.npz', 'test-scores.npz', 'metrics.json',
         'training-loss.json', 'frequency-recall.json', 'split.json', 'history.jsonl')


def frozen_split(seed):
    path, = (FROZEN / f'seed-{seed}' / 'hdn').glob(f'run-*/seed-{seed}/split.json')
    return path


def completed_run(root, arm, seed, *, required):
    candidates = sorted((root / arm / f'seed-{seed}').glob('run-*/summary.json'))
    if not candidates and not required:
        return None
    if len(candidates) != 1:
        raise ValueError(f'{arm} seed-{seed} needs exactly one completed 50-epoch-budget run, found {len(candidates)}')
    return candidates[0].parent


def check_config(run, arm, seed, budget):
    cfg = read_json(run / 'config.json')
    actual = {key: cfg[key] for key in BUDGET_FIELDS}
    if (actual != budget or cfg['seeds'] != [seed] or cfg['training_loss'] != arm
            or cfg['device'] != 'cuda' or cfg['smoke_test'] or cfg['audit_only'] or not cfg['save_scores']):
        raise ValueError(f'Unmatched training budget or configuration at {run}')
    return cfg


def check_objective(arm, params, counts, cfg):
    if arm == 'ldam-drw':
        validate_objective('ldam', params, counts)
        if (params['drw_start_epoch'] != 31 or cfg['drw_start_epoch'] != 31
                or params['drw_beta'] != .99 or cfg['drw_beta'] != .99
                or cfg['ldam_max_m'] != 5. or cfg['ldam_s'] != 1.):
            raise ValueError('Unexpected LDAM-DRW margins, beta, or activation epoch')
        rule = params['early_stopping']
        if rule['patience'] != 10 or rule['earliest_patience_stop_epoch'] != 40:
            raise ValueError('LDAM-DRW safeguard differs from the epoch-40 lock')
        expected, normalizer = effective_number_weights(counts, .99)
        np.testing.assert_allclose(params['class_weights'], expected, atol=1e-13, rtol=0)
        np.testing.assert_allclose(params['weight_normalizer'], normalizer, atol=1e-14, rtol=0)
    else:
        validate_objective(arm, params, counts)
    if arm == 'effective-focal' and (params['beta'], params['gamma']) != (.99, 2):
        raise ValueError('Unexpected Effective Focal beta or gamma')
    if arm == 'logit-adjusted' and cfg['la_tau'] != .5:
        raise ValueError('Unexpected configured logit-adjusted tau')


def check_history(folder, arm, seed, cfg, metrics):
    with (folder / 'history.jsonl').open(encoding='utf-8') as f:
        history = [json.loads(line) for line in f]
    epochs = len(history)
    if (not 1 <= epochs <= cfg['epochs'] or [r['epoch'] for r in history] != list(range(1, epochs+1))
            or not all(np.isfinite(r['train_loss']) and np.isfinite(list(r['validation'].values())).all()
                       for r in history)):
        raise ValueError(f'Invalid history in {folder}')
    if arm == 'ce' and epochs != 50:
        raise ValueError('Expected the archived CE run to have all 50 epochs')
    if metrics['seed'] != seed or (arm != 'ce' and metrics['actual_epochs'] != epochs):
        raise ValueError(f'Metrics do not match history in {folder}')
    earliest_stop = 40 if arm == 'ldam-drw' else 1
    if arm == 'ldam-drw' and [r['drw_active'] for r in history] != [i >= 31 for i in range(1, epochs+1)]:
        raise ValueError(f'DRW activation differs from the lock in {folder}')
    best = history[0]
    for record in history:
        if (record['validation']['F1'], -record['validation']['loss']) > (
                best['validation']['F1'], -best['validation']['loss']):
            best = record
        epoch = record['epoch']
        missed = epoch >= earliest_stop and epoch - best['epoch'] >= cfg['patience']
        if missed and epoch != epochs:
            raise ValueError(f'Run trained past its patience stop in {folder}')
    if epochs != cfg['epochs'] and (epochs < earliest_stop or epochs - best['epoch'] < cfg['patience']):
        raise ValueError(f'Run stopped before its budget or patience threshold in {folder}')
    if metrics['best_epoch'] != best['epoch'] or metrics['validation'] != best['validation']:
        raise ValueError(f'Checkpoint selection differs from validation history in {folder}')
    return epochs, best['epoch'], sum(r['seconds'] for r in history)


def load_run(run, arm, seed, budget, split_artifact, audit, validation, test, counts):
    cfg = check_config(run, arm, seed, budget)
    folder = run / f'seed-{seed}'
    files = {name: fingerprint(folder / name) for name in FILES}
    if files['split.json']['sha256'] != split_artifact['sha256'] or read_json(folder / 'split.json') != audit:
        raise ValueError(f'{arm} seed-{seed} split differs from the archive')
    loss = read_json(folder / 'training-loss.json')
    if loss['name'] != arm or loss['class_counts'] != counts.tolist() or loss['validation_loss'] != 'ce':
        raise ValueError(f'{arm} seed-{seed} loss metadata differs from the frozen split')
    check_objective(arm, loss['parameters'], counts, cfg)
    metrics = read_json(folder / 'metrics.json')
    actual_epochs, best_epoch, seconds = check_history(folder, arm, seed, cfg, metrics)
    finished = read_json(run / 'summary.json')
    if finished['smoke_test'] or finished['runs'] != [metrics]:
        raise ValueError(f'{arm} seed-{seed} summary differs from the finished run')
    saved = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
    if saved['epoch'] != best_epoch or saved['class_ids'] != list(range(1, NUM_RELATIONS+1)):
        raise ValueError(f'{arm} seed-{seed} checkpoint differs from its epoch or class lock')
    val_p, val_point = verify_scores(folder, validation, 'validation')
    test_p, test_point = verify_scores(folder, test, 'test')
    for label, subset, scores, point in (('validation', validation, val_p, val_point), ('test', test, test_p, test_point)):
        y = subset.Y.to_numpy()
        # Warm scores were inferred again after loading best.pt. AP can change slightly on near ties.
        np.testing.assert_allclose(point_ap(y, scores, CLASSES), point['AUPR'],
                                   atol=1e-5 if label == 'validation' else 2e-12, rtol=0, err_msg=f'{arm} {label}')
        np.testing.assert_allclose(np.mean(y == scores.argmax(1)), point['Accuracy'],
                                   atol=2e-12, rtol=0, err_msg=f'{arm} {label}')
    evidence = dict(run_path=str(run.resolve()), actual_epochs=actual_epochs, best_epoch=best_epoch,
                    checkpoint_architecture=saved['model_args'], loss=loss['parameters'], files=files,
                    config=fingerprint(run / 'config.json'), summary=fingerprint(run / 'summary.json'),
                    validation=val_point, test=test_point, training_seconds=seconds)
    if arm == 'ldam-drw':
        evidence['drw_trained_epochs'] = actual_epochs-30
        evidence['selected_checkpoint_used_drw'] = best_epoch >= 31
    return val_p, test_p, evidence


def frozen_scores(seed, train, test, fps, sizes, targets, fusion, fits, archived, ce):
    name = f'seed-{seed}'
    source = FROZEN / name / 'hdn-arms/test-scores.npz'
    streams, artifact = replay_test(name, train, test, {source: {'HDN': 'HDN', 'P10': 'P10'}},
                                    fps, sizes, targets, fusion)
    np.testing.assert_array_equal(ce, streams.scores['HDN'], err_msg='50-epoch CE probability archive')
    replay = p10_plugin(streams, ce, fusion)
    p10 = streams.scores['P10']
    np.testing.assert_allclose(replay, p10, atol=1e-7, rtol=0, err_msg='Frozen P10 FP32 replay')
    meta = stack_plugin(streams, ce, 'meta_stack', fits['meta_stack'])
    pure = stack_plugin(streams, ce, 'nonparam_stack', fits['nonparam_stack'])
    y = test.Y.to_numpy()
    archive_metrics = archived['results'][name]['metrics']
    g3 = streams.frame.group.eq('G3').to_numpy()
    for name, scores in (('meta_stack_linear', meta), ('nonparam_stack_linear', pure)):
        for scope, mask, classes in (('all', np.ones(len(y), dtype=bool), CLASSES),
                                      ('G3', g3, np.unique(y[g3]))):
            expected = archive_metrics[scope]['metrics'][name]
            label, p = y[mask], scores[mask]
            decision = p.argmax(1)
            f1 = f1_score(label, decision, labels=classes, average='macro', zero_division=0)
            current = (f1, point_ap(label, p, classes), np.mean(label == decision))
            np.testing.assert_allclose(current, [expected[k] for k in ('macro_f1', 'macro_ap', 'accuracy')],
                                       atol=2e-12, rtol=0, err_msg=f'{seed} {name} {scope}')
    return streams, p10, meta, pure, dict(scores=artifact, source=fingerprint(source),
                                         P10_replay_max_abs=float(abs(replay-p10).max()))


def prepare_predictions(validation, val_scores, test_scores, counts, streams, fusion, fit, frozen):
    standalone = test_scores.copy()
    log_prior = np.log(counts / counts.sum())
    restored = softmax(np.log(test_scores['logit-adjusted'].astype(float) + 1e-12)+.5*log_prior, axis=1)
    standalone['logit-adjusted+prior'] = restored
    blends = {}
    for arm in LOSSES:
        choice, grid = select_blend(validation.Y.to_numpy(), counts, val_scores['ce'], val_scores[arm])
        weight = choice['weight']
        name = 'blend_' + arm.replace('-', '_')
        standalone[name] = ((1-weight)*test_scores['ce'] + weight*test_scores[arm]
                            if weight else test_scores['ce'])
        blends[name] = dict(selected=choice, grid=grid)
    plug_ins = (*BACKBONES, 'logit-adjusted+prior', 'blend_effective_focal')
    locked_p10, locked_meta, nonparam = frozen
    p10 = {f'P10[{name}]': locked_p10 if name == 'ce' else p10_plugin(streams, standalone[name], fusion)
           for name in plug_ins}
    p10.update({name: streams.scores[name] for name in P10_REFS})
    meta = {f'MetaStack[{name}]': locked_meta if name == 'ce' else stack_plugin(
        streams, standalone[name], 'meta_stack', fit) for name in plug_ins}
    meta['nonparam_stack_linear'] = nonparam
    return dict(standalone=standalone, p10=p10, meta_stack=meta), blends


class FrozenColdBootstrap(ColdBootstrap):
    """P12/P14 metrics using the same ordered drug universe as Phases 3 and 5."""

    def __init__(self, frame, labels, counts, cold_drugs, weights, device):
        self.y, self.device = labels.copy(), device
        self.n, self.weights = len(cold_drugs), weights
        observed = frame.drug.to_numpy(dtype=str)
        if not np.isin(observed, cold_drugs).all():
            raise ValueError('Test row cold drug is outside the frozen held-out drug grid')
        self.cluster = np.searchsorted(cold_drugs, observed)
        support = cluster_counts(self.cluster, self.y, self.n, NUM_RELATIONS)
        self.support = weights @ support
        low, high = np.quantile(counts, [.25, .75])
        self.tail, self.head = counts <= low, counts >= high
        self.covered_tail = self.tail & ((support > 0).sum(0) >= 3)
        self.g3 = frame.group.eq('G3').to_numpy()
        self.g3_events = np.unique(self.y[self.g3])
        self.info = dict(test_rows=len(frame), cold_drugs=int(np.unique(observed).size), held_out_drugs=self.n,
                         tail_test_rows=int(self.tail[labels].sum()), head_test_rows=int(self.head[labels].sum()),
                         G3_rows=int(self.g3.sum()), G3_classes=len(self.g3_events),
                         tail_classes=(CLASSES[self.tail]+1).tolist(), head_classes=(CLASSES[self.head]+1).tolist(),
                         covered_tail_classes=(CLASSES[self.covered_tail]+1).tolist())


def references(layer, arm):
    if layer == 'standalone':
        return ('ce',) if arm != 'ce' else ()
    candidates = P10_CONTRASTS if layer == 'p10' else META_CONTRASTS
    prefix = 'P10[' if layer == 'p10' else 'MetaStack['
    return tuple(ref for ref in candidates if ref != arm) if arm.startswith(prefix) else ()


def evaluate_layers(scores, bootstrap):
    layers, shared = {}, {}
    for layer, predictions in scores.items():
        check_probabilities(predictions, len(bootstrap.y))
        draws, cache = {}, {}
        for arm, p in predictions.items():
            if id(p) not in cache:
                print(f'  {layer} {arm}', flush=True)
                cache[id(p)] = bootstrap.assess(p)
            draws[arm] = cache[id(p)]
        arms = layers[layer] = {}
        for arm, metrics in draws.items():
            point = {key: int(values[0]) if key in COUNT_METRICS else float(values[0])
                     for key, values in metrics.items()}
            pairs = {}
            for ref in references(layer, arm):
                pairs[ref] = {}
                for key, values in metrics.items():
                    delta = (values - draws[ref][key]) * (1 if key in COUNT_METRICS else 100)
                    pairs[ref][key] = interval(delta[0], delta[1:REPLICATES+1])
                    shared[f'{layer}/{arm}/{ref}/{key}'] = delta[REPLICATES+1:]
            arms[arm] = dict(metrics=point, paired_differences=pairs)
    return layers, shared


def write_comparison(path, results, mean):
    fields = ('scope', 'layer', 'arm', 'reference', 'metric', 'point', 'point_unit',
              'difference', 'confidence_low', 'confidence_high', 'difference_unit')
    pending = path.with_suffix('.pending.csv')
    with pending.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for scope, layers in {**{f'seed-{seed}': r['layers'] for seed, r in results.items()}, 'mean': mean}.items():
            for layer, arms in layers.items():
                for arm, entry in arms.items():
                    for metric, point in entry['metrics'].items():
                        is_count = metric in COUNT_METRICS
                        base = dict(scope=scope, layer=layer, arm=arm, metric=metric,
                                    point=point if is_count else 100*point,
                                    point_unit='classes' if is_count else 'percent')
                        if not entry['paired_differences']:
                            writer.writerow(base)
                        for reference, d in entry['paired_differences'].items():
                            ci = d[metric]
                            lo, hi = ci['confidence_interval']
                            writer.writerow(dict(**base, reference=reference, difference=ci['estimate'],
                                                 confidence_low=lo, confidence_high=hi,
                                                 difference_unit='classes' if is_count else 'percentage points'))
    pending.replace(path)


def archive_fits():
    route = ARCHIVE / 'route2-f1'
    summary_path, calibration_path = route / 'summary.json', route / 'calibration.json'
    frozen = read_json(summary_path)
    artifact = fingerprint(calibration_path)
    if artifact != frozen['calibration']:
        raise ValueError('Route 2 calibration differs from its archive')
    calibration = read_json(calibration_path)
    fits = {name: calibration['stacks'][name+'_linear']['raw_fit'] for name in ('meta_stack', 'nonparam_stack')}
    return fits, frozen, dict(summary=fingerprint(summary_path), calibration=artifact,
                              inherited_overlap=calibration['overlap'])


def evaluate_seed(seed, parts, source_audit, path, budget, root, fps, sizes, targets, fusion, fits, archived,
                  shared_weights, shared_index, audit_only, device):
    start = perf_counter()
    train, validation, test = parts
    audit = audit_split(parts, source_audit)
    if audit != read_json(path):
        raise ValueError(f'Reconstructed seed-{seed} differs from its frozen split')
    split_artifact = fingerprint(path)
    counts = np.bincount(train.Y, minlength=NUM_RELATIONS)
    val_scores, test_scores, runs = {}, {}, {}
    for arm in BACKBONES:
        run_path = path.parent.parent if arm == 'ce' else completed_run(root, arm, seed, required=not audit_only)
        if run_path is None:
            continue
        val_scores[arm], test_scores[arm], runs[arm] = load_run(
            run_path, arm, seed, budget, split_artifact, audit, validation, test, counts)
        if runs[arm]['checkpoint_architecture'] != runs['ce']['checkpoint_architecture']:
            raise ValueError(f'{arm} seed-{seed} checkpoint architecture differs from CE')
    streams, p10, meta, nonparam, evidence = frozen_scores(seed, train, test, fps, sizes, targets, fusion, fits,
                                                           archived, test_scores['ce'])
    print(f"seed-{seed} verified split, frozen CE, P10 and Route 2 stacks, {len(runs)-1}/{len(LOSSES)} new runs, "
          f"P10 replay max error {evidence['P10_replay_max_abs']:.3g}", flush=True)
    if audit_only:
        return None, None

    cold = np.asarray(sorted(audit['held_out_drug_ids']))
    seed_draws = np.random.default_rng([4078, seed]).exponential(size=(REPLICATES, len(cold)))
    weights = np.vstack((np.ones(len(cold)), seed_draws, shared_weights[:, [shared_index[d] for d in cold]]))
    bootstrap = FrozenColdBootstrap(streams.frame, test.Y.to_numpy(), counts, cold, weights, device)
    scores, blends = prepare_predictions(validation, val_scores, test_scores, counts, streams, fusion,
                                         fits['meta_stack'], (p10, meta, nonparam))
    layers, draws = evaluate_layers(scores, bootstrap)
    for arm, evidence_run in runs.items():
        actual = layers['standalone'][arm]['metrics']
        expected = evidence_run['test']
        np.testing.assert_allclose([actual[k] for k in ('macro_f1', 'macro_ap', 'accuracy')],
                                   [expected[k] for k in ('F1', 'AUPR', 'Accuracy')], atol=2e-12, rtol=0)
        recall = read_json(Path(evidence_run['files']['frequency-recall.json']['path']))
        np.testing.assert_allclose(actual['tail_macro_recall'], recall['test']['tail']['macro_recall'],
                                   atol=2e-12, rtol=0)
    return dict(seed=seed, budget=budget, split=split_artifact, cohort=bootstrap.info,
                row_index_sha256=audit['row_index_sha256'], class_counts=counts.tolist(), runs=runs,
                blends=blends, frozen=evidence, layers=layers, bootstrap_seed=[4078, seed],
                seconds=perf_counter()-start), draws


def summarize(results, shared):
    first = results[SEEDS[0]]['layers']
    summary = {}
    for layer, arms in first.items():
        summary[layer] = {}
        for arm, record in arms.items():
            points = [r['layers'][layer][arm]['metrics'] for r in results.values()]
            pairs = {}
            for ref, metrics in record['paired_differences'].items():
                pairs[ref] = {}
                for key in metrics:
                    estimates = [r['layers'][layer][arm]['paired_differences'][ref][key]['estimate']
                                 for r in results.values()]
                    samples = np.mean([d[f'{layer}/{arm}/{ref}/{key}'] for d in shared.values()], axis=0)
                    pairs[ref][key] = interval(np.mean(estimates), samples)
            summary[layer][arm] = dict(metrics=mean_metrics(points), paired_differences=pairs)
    return summary


def run(root, out, audit_only):
    paths = {seed: frozen_split(seed) for seed in SEEDS}
    configs = {seed: read_json(path.parent.parent / 'config.json') for seed, path in paths.items()}
    budgets = {seed: {field: cfg[field] for field in BUDGET_FIELDS} for seed, cfg in configs.items()}
    for seed, budget in budgets.items():
        if budget != dict(budgets[SEEDS[0]], seeds=[seed]) or any(budget[k] != v for k, v in BUDGET.items()):
            raise ValueError('The archived CE runs differ from the required common training budget')
    budget = budgets[SEEDS[0]]
    data = Path(budget['sa_ddi_dir'])
    if data.resolve() != SA_DDI.resolve() or fingerprint(data / 'dataset.py')['sha256'] != budget['split_source_sha256']:
        raise ValueError('Current split source differs from the archived training budget')
    sys.path.insert(0, str(data))
    sys.path.insert(0, str(HERE))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    import train_ddi86

    if Path(train_ddi86.__file__).resolve().parent != HERE:
        raise ImportError('Expected the repository-local train_ddi86')
    source = data / 'data/drugbank.tab'
    source_artifact = fingerprint(source)
    lock = read_json(P10 / 'split-lock.json')
    if source_artifact['sha256'] != lock['source_data_sha256']:
        raise ValueError('DrugBank source differs from the frozen P10 source')
    mechanism = lock['mechanism_files']
    channels, provenance, _ = bio2rdf(Path(mechanism[0]['path']).parent)
    if provenance['files'] != mechanism:
        raise ValueError('Bio2RDF source differs from the frozen P10 source')
    targets = channels['bio2rdf_target']['profiles']
    fusion_path = P10 / 'fusion-lock.json'
    fusion = read_json(fusion_path)
    if {key: fusion[key]['weight'] for key in FUSION_WEIGHTS} != FUSION_WEIGHTS:
        raise ValueError('P10 weights differ from the frozen experiment')
    fits, archived, fit_provenance = archive_fits()
    rows, _, _ = load_drug_type_data(source, data / 'data/preprocessed/drugbank/drug_data.pkl')
    fps, sizes = chemistry(drug_ids(rows))
    held_out = [read_json(p)['held_out_drug_ids'] for p in paths.values()]
    shared_drugs = sorted(set().union(*held_out))
    shared_index = {d: i for i, d in enumerate(shared_drugs)}
    shared_weights = np.random.default_rng([4078, 0]).exponential(size=(REPLICATES, len(shared_drugs)))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results, shared = {}, {}
    for seed in SEEDS:
        parts, audit = split_single_cold_drug_types(rows, seed)
        packet, draws = evaluate_seed(seed, parts, audit, paths[seed], budgets[seed], root, fps, sizes,
                                      targets, fusion, fits, archived, shared_weights, shared_index, audit_only, device)
        if not audit_only:
            path = out / f'seed-{seed}' / 'results.json'
            save_json(path, packet)
            results[seed] = dict(packet, results_file=fingerprint(path))
            shared[seed] = draws
    if audit_only:
        print('All three frozen cohorts passed archive audit.', flush=True)
        return

    mean = summarize(results, shared)
    csv_path = out / 'comparison.csv'
    write_comparison(csv_path, results, mean)
    summary = dict(seeds=list(SEEDS), results=results, mean=mean, comparison=fingerprint(csv_path),
                   sources=dict(evaluator=fingerprint(Path(__file__)), drugbank=source_artifact, mechanism=mechanism,
                                fusion=fingerprint(fusion_path), route2=fit_provenance),
                   bootstrap=dict(replicates=REPLICATES, per_seed='[4078, seed]', mean_seed=[4078, 0],
                                  shared_drugs=len(shared_drugs), interval='2.5th and 97.5th percentiles',
                                  unit='Cold drug, with the same draw for recurring drugs in the three-seed mean'),
                   definitions=dict(budget='50 epochs maximum, matched patience 10, warm validation checkpoint selection',
                                    tail='Training class count at or below the first quartile',
                                    head='Training class count at or above the third quartile',
                                    G3='Cold drug max Morgan Tanimoto below 0.40, using observed classes in G3',
                                    blends='P13 selection on each seed warm validation; weight is the long-tail arm share',
                                    difference_units='Percentage points for rates, classes for zero-recall counts'),
                   limitations=['The fixed Phase 1 stacks retain the provenance of their original calibration. '
                                'No Stage 2 gate is refit in this evaluation.'])
    save_json(out / 'summary.json', summary)
    print(f'Wrote {out / "summary.json"} and {csv_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--audit-only', action='store_true',
                        help='Verify frozen anchors and any completed new runs without writing results.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.training_root.resolve(), args.out.resolve(), args.audit_only)


if __name__ == '__main__':
    main()

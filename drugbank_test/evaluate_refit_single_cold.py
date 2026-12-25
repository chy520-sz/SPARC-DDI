"""Refit DDI86 gates on within-training cold drugs for each seed and loss."""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import evaluate_long_tail_three_seeds_stage2 as outer
import evaluate_route2_f1 as gate
from audit_p42_repeat import read_json
from evaluate_long_tail_suite import stack_plugin
from train_ddi86 import SA_DDI, audit_split, frequency_recall
from train_inner_coldval_backbones import OUT, make_inner_split


RESULTS = OUT.parent / 'tail-only'


def evaluate(prob, labels, counts):
    gate.check_probabilities({'prediction': prob}, len(labels))
    pred = prob.argmax(1)
    recall = frequency_recall(prob, labels, counts)
    return dict(macro_f1=gate.macro_f1(labels, pred), macro_ap=gate.point_ap(labels, prob, gate.EVENTS),
                accuracy=float((labels == pred).mean()), tail_recall=recall['tail']['macro_recall'])


def fit_gate(inputs, labels, counts, folds, form):
    grid = {}
    for penalty in gate.L2_GRID:
        scores, _ = gate.stack_oof(inputs, labels, counts, folds, form, penalty, 'cuda')
        grid[penalty] = gate.macro_f1(labels, scores.argmax(1))
    best = max(grid, key=grid.get)
    model = inputs.fit(np.ones(len(labels), dtype=bool), labels, counts, form, best, 'cuda')
    return model, grid


def summarize(results):
    rows = []
    for seed in outer.SEEDS:
        for path in sorted((results / f'seed-{seed}').glob('*/results.json')):
            for name, metrics in read_json(path)['metrics'].items():
                rows.append(dict(seed=seed, model=name, **metrics))
    for model in sorted({row['model'] for row in rows}):
        group = [row for row in rows if row['model'] == model]
        if len(group) == len(outer.SEEDS):
            for label, stat in [('mean', np.mean), ('sd', lambda x: np.std(x, ddof=1))]:
                values = {k: stat([row[k] for row in group]) for k in list(group[0])[2:]}
                rows.append(dict(seed=label, model=model, **values))
    pending = results / 'comparison.tmp'
    with pending.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(results / 'comparison.csv')


def run_seed(seed, parts, source, fps, sizes, targets, fusion, ce=False):
    train, warm, test = parts
    name = f'seed-{seed}'
    path = outer.frozen_split(seed)
    audit = audit_split(parts, source)
    if audit != read_json(path):
        raise ValueError(f'{name} split mismatch')
    cfg = read_json(path.parent.parent / 'config.json')
    budget = {key: cfg[key] for key in outer.BUDGET_FIELDS}
    bank, _, cold, inner = make_inner_split(train, warm, test, seed)
    inner['outer_split_lock'] = outer.fingerprint(path)
    # A nominally known partner can lose all its edges in the inner split.
    known = outer.drug_ids(bank)
    keep = (cold.ID1.isin(known) ^ cold.ID2.isin(known)).to_numpy()
    calibration_rows = cold.loc[keep]
    print(name, 'excluded inner double-cold rows:', int((~keep).sum()), flush=True)
    frame, _ = gate.group_test_drugs(bank, calibration_rows, fps, sizes)
    folds = gate.drug_folds(frame, seed)
    fold_audit = gate.audit_folds(calibration_rows, frame, folds)
    selected = read_json(gate.BASE / name / 'results.json')['validation']
    archive = outer.FROZEN / name / 'hdn-arms/test-scores.npz'
    streams, _ = gate.replay_test(name, train, test, {archive: {'HDN': 'HDN', 'P10': 'P10'}},
                                  fps, sizes, targets, fusion)
    counts = gate.class_counts(train.Y.to_numpy())
    inner_counts = gate.class_counts(bank.Y.to_numpy())
    y = test.Y.to_numpy()
    results = outer.ARCHIVE / 'ce-refit/db86' if ce else RESULTS
    for loss in (('ce',) if ce else outer.LOSSES):
        folder = results / name / loss
        folder.mkdir(exist_ok=True, parents=True)
        run = path.parent.parent if ce else outer.completed_run(outer.ROOT, loss, seed, required=True)
        _, hdn, evidence = outer.load_run(run, loss, seed, budget, outer.fingerprint(path), audit, warm, test, counts)
        inner_root = results.parent / 'inner' if ce and seed != 42 else OUT
        arm = inner_root / name / loss
        print(name, loss, 'outer verified, waiting for inner scores', flush=True)
        while not (arm / 'metrics.json').exists():
            time.sleep(20)
        if read_json(arm / 'inner-split.json') != inner or read_json(arm / 'training-loss.json')['name'] != loss:
            raise ValueError(f'{arm} inner run mismatch')
        with np.load(arm / 'inner-cold-val-scores.npz') as data:
            np.testing.assert_array_equal(data['row'], cold.index)
            np.testing.assert_array_equal(data['y'], cold.Y)
            calibration = gate.replay(bank, calibration_rows, data['p'][keep].astype(float), fps, sizes, targets,
                                      selected, fusion, frame)
        predictions = {}
        fits = {}
        inputs = gate.StackInputs(calibration, 'meta_stack')
        for form in (('linear',) if ce else gate.FORMS):
            key = f'meta_stack_{form}[{loss}]'
            model, grid = fit_gate(inputs, calibration_rows.Y.to_numpy(), inner_counts, folds, form)
            fits[key] = dict(model=model, oof_f1=grid)
            predictions[key] = stack_plugin(streams, hdn, 'meta_stack', model)
        metrics = {key: evaluate(p, y, counts) for key, p in predictions.items()}
        np.savez_compressed(folder / 'test-scores.npz', row=test.index.to_numpy(), y=y, **predictions)
        gate.save_json(folder / 'results.json', dict(seed=seed, loss=loss, outer=evidence, folds=fold_audit,
                                                excluded_inner_rows=int((~keep).sum()),
                                                inner=read_json(arm / 'metrics.json'), fits=fits, metrics=metrics))
        summarize(results)
        print(name, loss, metrics, flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ce', action='store_true')
    args = parser.parse_args()
    sys.path.insert(1, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    lock = read_json(outer.P10 / 'split-lock.json')
    source = SA_DDI / 'data/drugbank.tab'
    mechanism = lock['mechanism_files']
    channels, provenance, _ = outer.bio2rdf(Path(mechanism[0]['path']).parent)
    if provenance['files'] != mechanism or outer.fingerprint(source)['sha256'] != lock['source_data_sha256']:
        raise ValueError('DrugBank or target data changed')
    rows, _, _ = load_drug_type_data(source, SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    fps, sizes = outer.chemistry(outer.drug_ids(rows))
    fusion = read_json(outer.P10 / 'fusion-lock.json')
    for seed in outer.SEEDS:
        parts, source_audit = split_single_cold_drug_types(rows, seed)
        run_seed(seed, parts, source_audit, fps, sizes, channels['bio2rdf_target']['profiles'], fusion, args.ce)


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()

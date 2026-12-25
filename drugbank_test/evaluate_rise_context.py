"""Replay the archived RISE-DDI ablations on the P13 shared test rows."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from p1_group_metrics import N_CLASSES, cluster_counts, interval


ROOT = Path(__file__).resolve().parents[1]
RISE = ROOT.parents[1] / 'RISE-DDI-main/RISE-DDI-main'
RUN = RISE / 'runs/ddi86/camol-recog-seed0-50e-p10-reuse-a0'
P13 = ROOT / 'save/ddi86/proalign/seed-0/molecular/replace/test-scores.npz'
OUT = ROOT / 'save/ddi86/rise-context-comparison/seed-0'
CASES = ('A0', 'A1', 'A2', 'B1', 'B2')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def capture_scores(trainer, predictor, sampler, loader, kg, config, labels, masks):
    captured = []
    metric = trainer.compute_metrics

    def record(targets, probabilities):
        np.testing.assert_array_equal(targets, labels)
        captured.append(probabilities)
        return metric(targets, probabilities)

    # The upstream evaluator owns batching, policy sampling, seeding and scoring.
    with patch.object(trainer, 'compute_metrics', record):
        metrics = trainer.evaluate(predictor, sampler, loader, kg, config, 0, cohorts=masks)
    probabilities, = captured
    return probabilities, metrics


def verify_replay(expected, measured):
    for stored, replay in ((expected, measured), *[(values, measured['cohorts'][group])
                                                for group, values in expected['cohorts'].items()]):
        for metric in ('F1', 'AUPR'):
            np.testing.assert_allclose(stored[metric], replay[metric], atol=5e-5, rtol=0)


def fixed_vote(context, references, strength, class_counts, projection_width):
    votes = np.empty((len(references), N_CLASSES), dtype=np.float32)
    event_cols = slice(2 * projection_width, 2 * projection_width + N_CLASSES)
    for start in range(0, len(references), 4096):
        block = slice(start, start + 4096)
        events = context.node_features[references[block].long(), event_cols].float()
        votes[block] = (events * strength[block].float()[..., None]).sum((1, 2)).numpy()
    votes += 1e-6 * class_counts / class_counts.sum()
    return votes / votes.sum(1, keepdims=True)


def frequency_metrics(labels, predictions, counts, cold_drugs, replicates):
    events = np.arange(N_CLASSES)
    drugs, clusters = np.unique(cold_drugs, return_inverse=True)
    weights = np.vstack((np.ones(len(drugs)), np.random.default_rng(8071).exponential(size=(replicates, len(drugs)))))
    total = weights @ cluster_counts(clusters, labels, len(drugs), N_CLASSES)
    low, high = np.quantile(counts, [.25, .75])
    observed = total[0] > 0
    tail, head = (counts <= low) & observed, (counts >= high) & observed
    metrics, draws = {}, {}
    for arm, probabilities in predictions.items():
        guess = probabilities.argmax(1)
        hit = guess == labels
        correct = weights @ cluster_counts(clusters[hit], labels[hit], len(drugs), N_CLASSES)
        predicted = weights @ cluster_counts(clusters, guess, len(drugs), N_CLASSES)
        f1 = np.divide(2 * correct, total + predicted, out=np.zeros_like(correct), where=(total + predicted) > 0)
        recall = np.divide(correct, total, out=np.zeros_like(correct), where=total > 0)
        draws[arm] = dict(overall_f1=f1.mean(1), tail_f1=f1[:, tail].mean(1), tail_recall=recall[:, tail].mean(1),
                          head_f1=f1[:, head].mean(1), head_recall=recall[:, head].mean(1))
        metrics[arm] = {name: float(values[0]) for name, values in draws[arm].items()}
        for name, group in (('tail', tail), ('all', observed)):
            metrics[arm][f'{name}_zero_recall_event_ids'] = (events[group & (correct[0] == 0)] + 1).tolist()
    comparisons = (('B1', 'A0'), ('B2', 'B1'), ('B1', 'P13'), ('B2', 'P13'), ('B1', 'train_vote'))
    differences = {}
    for left, right in comparisons:
        differences[f'{left}_minus_{right}'] = {}
        for name, values in draws[left].items():
            delta = 100 * (values - draws[right][name])
            differences[f'{left}_minus_{right}'][name] = interval(delta[0], delta[1:])
    return dict(tail_rows=int(tail[labels].sum()), head_rows=int(head[labels].sum()), cold_drugs=len(drugs),
                tail_event_ids=(events[tail] + 1).tolist(), head_event_ids=(events[head] + 1).tolist(),
                replicates=replicates, metrics=metrics, differences_pp=differences)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(args.out / 'numba-cache')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.rise.resolve()))
    import train_ddi86 as trainer
    from ddi86_data import KnowledgeGraph, PairDataset, collate_eval_pairs, load_sa_rows, molecule_graphs
    from ddi86_reference import PROJECTION_WIDTH, build_context
    from model.ddi86_context import add_fragments
    from train_ddi86_context import make_predictor, read_groups
    from verify_ddi86_context import query_references

    torch.set_num_threads(4)
    config = SimpleNamespace(**read_json(args.run / 'config.json'))
    report = read_json(args.run / 'summary.json')
    provenance = read_json(args.run / 'acceptance-provenance.json')
    if config.seeds != [0] or config.smoke_test or not set(CASES) <= report['cases'].keys():
        raise ValueError('Expected the completed RISE-DDI seed 0 ablation suite')
    raw, rows, structures, splits = load_sa_rows(Path(config.sa_source), ['single-cold'], [0])
    frames = [raw.iloc[indices] for indices in splits['splits']['single-cold']['0']['indices']]
    train, _, test = frames
    with np.load(args.run / 'split_indices.npz') as saved:
        for name, frame in zip(trainer.SPLIT_NAMES, frames):
            np.testing.assert_array_equal(frame.index, saved[name])
    counts = np.bincount(train.Y.to_numpy() - 1, minlength=N_CLASSES)
    labels = test.Y.to_numpy() - 1
    with np.load(args.p13) as archive:
        for key, value in (('row', test.index.to_numpy()), ('y', labels), ('head', test.ID1.to_numpy(dtype=str)),
                           ('tail', test.ID2.to_numpy(dtype=str))):
            np.testing.assert_array_equal(archive[key], value)
        cold, p13 = archive['cold_drug'], archive['D0']
    groups = read_groups(Path(config.groups) / 'split-0/test-pair-groups.csv', train, test)
    np.testing.assert_array_equal(cold, groups.drug.to_numpy(dtype=str))
    masks = {group: groups.group.eq(group).to_numpy() for group in sorted(groups.group.unique())}

    kg = KnowledgeGraph(Path(config.kg_source), rows, structures, config.fixed_num)
    if kg.signature != read_json(args.run / 'data.json')['kg_signature']:
        raise ValueError('RISE-DDI background graph differs from the archived graph')
    context, audit = build_context(*frames, structures, kg, 0)
    if audit != read_json(args.run / 'reference_graph.json'):
        raise ValueError('Reconstructed references differ from the archived training bank')
    molecules = molecule_graphs(structures, kg.ids)
    add_fragments(structures, kg.ids, molecules)
    relations = max(int(m.sp_edge_rel.max()) for m in molecules.values()) + 1
    ppr_name = f'ppr-v1-{kg.signature}-{config.eps:g}.npz'
    cache = Path(config.output_dir) / 'cache' / ppr_name
    if cache.is_file():
        with np.load(cache) as saved:
            ppr = torch.from_numpy(saved['keys']), torch.from_numpy(saved['values'])
    else:
        ppr = kg.ppr(args.out / 'ppr', config.eps)
    loader = DataLoader(PairDataset(test, kg.ids, molecules), batch_size=config.batch_size,
                        collate_fn=collate_eval_pairs)

    results, probabilities = {}, {'P13': p13}
    checkpoints = {}
    for case in CASES:
        record = report['cases'][case]
        checkpoint = Path(record['checkpoint']) if case == 'A0' else args.run / case / record['checkpoint']
        predictor, sampler = make_predictor(case, config, kg, ppr, relations, context if case.startswith('B') else None)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['epoch'] != record['best_epoch']:
            raise ValueError(f'{case} checkpoint differs from the selected epoch')
        predictor.load_state_dict(state['predictor'])
        sampler.load_state_dict(state['sampler'])
        del state
        probabilities[case], results[case] = capture_scores(trainer, predictor, sampler, loader, kg, config, labels, masks)
        verify_replay(record['test'], results[case])
        checkpoints[case] = dict(path=str(checkpoint), sha256=digest(checkpoint),
                                 epochs=record['epochs_trained'], best_epoch=record['best_epoch'])
        print(f'{case} reproduced: overall {results[case]["F1"]:.2%}, BRICS G3 {results[case]["cohorts"]["G3"]["F1"]:.2%}',
              flush=True)
        del predictor, sampler

    endpoints = test[['ID1', 'ID2']].apply(lambda column: column.map(kg.ids)).to_numpy(dtype=np.int64, copy=True)
    references, strength = query_references(context, endpoints)
    probabilities['train_vote'] = fixed_vote(context, references, strength, counts, PROJECTION_WIDTH)
    for arm in ('P13', 'train_vote'):
        p = probabilities[arm]
        results[arm] = {**trainer.compute_metrics(labels, p), 'cohorts': trainer.cohort_metrics(labels, p, masks)}
    verify_replay(provenance['train_only_vote'], results['train_vote'])
    for p in probabilities.values():
        np.testing.assert_allclose(p.sum(1), 1., atol=2e-6, rtol=0)
    packet = dict(seed=0, test_rows=len(test), checkpoints=checkpoints, rise_run=str(args.run),
                  rise_summary_sha256=digest(args.run / 'summary.json'), p13_scores_sha256=digest(args.p13),
                  overall_and_brics=results, frequency=frequency_metrics(labels, probabilities, counts, cold, args.replicates))
    staged = args.out / 'test-scores.pending.npz'
    np.savez_compressed(staged, row=test.index.to_numpy(), y=labels, cold_drug=cold,
                        brics_group=groups.group.to_numpy(dtype=str), **probabilities)
    staged.replace(args.out / 'test-scores.npz')
    staged_report = args.out / 'comparison.pending.json'
    staged_report.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    staged_report.replace(args.out / 'comparison.json')
    print(args.out / 'comparison.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rise', type=Path, default=RISE)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--p13', type=Path, default=P13)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--replicates', type=int, default=1000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error('Use at least one cold-drug bootstrap replicate.')
    run(args)

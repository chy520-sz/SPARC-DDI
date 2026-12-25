"""Compare nonparametric DDI86 baselines against row-aligned P10 and RISE-B1."""

import argparse
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from audit_p42_repeat import read_json
from audit_p83_label_transfer import K
from audit_p84_fusion import fuse
from evaluate_rise_context import fixed_vote
from nonparametric_ddi86 import GRAPH_K, K_GRID, WALK_DECAY, WALK_LENGTHS, Retrieval
from p14_aligned_metrics import metric_draws
from p1_group_metrics import N_CLASSES, cluster_counts, interval
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import SA_DDI, audit_split, write_json
from train_p10_confirmation import locked_partition, row_hash


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'save/ddi86'
FROZEN = ARCHIVE / 'frozen-three-seeds'
P10 = ARCHIVE / 'p10-relation-transfer/seed-0'
RISE = ROOT.parents[1] / 'RISE-DDI-main/RISE-DDI-main'
SCOPES = ('seed-0', 'seed-42', 'seed-1002', 'seed-1005', 'p10-confirmation')
EVENTS = np.arange(N_CLASSES)
KNNS = ('morgan_knn', 'target_knn', 'target_then_morgan_knn')
PROPAGATION = ('morgan_propagation', 'target_then_morgan_propagation')


def original_data(name, rows, split_single_cold):
    seed = int(name.split('-')[1])
    parts, audit = split_single_cold(rows, seed)
    train, warm, test = parts
    if seed == 0:
        archived = read_json(ARCHIVE / 'p10-original-two-seeds/summary.json')['seeds']['0']
        lock = audit_split(parts, audit)
        if (lock['row_index_sha256'] != archived['hashes'] or lock['split_sizes'] != archived['split_sizes']):
            raise ValueError('Seed 0 split differs from archived P10')
        rise_split = RISE / 'runs/ddi86/camol-recog-seed0-50e-p10-reuse-a0/split_indices.npz'
        with np.load(rise_split) as split:
            for key, part in zip(('train', 'validation', 'test'), parts):
                np.testing.assert_array_equal(split[key], part.index)
        hdn_path = ARCHIVE / 'p10-original-two-seeds/seed-0.npz'
        b1_path = ARCHIVE / 'rise-context-comparison/seed-0/test-scores.npz'
        sources = {hdn_path: {'HDN': 'hdn', 'P10': 'p'}, b1_path: {'B1': 'B1', 'rise_train_vote': 'train_vote'}}
    else:
        base = FROZEN / name
        split_path, = (base / 'hdn').glob(f'run-*/{name}/split.json')
        lock = audit_split(parts, audit)
        rise_lock = read_json(base / 'rise-b1/split.json')
        if (lock != read_json(split_path) or lock['row_index_sha256'] != rise_lock['row_index_sha256']):
            raise ValueError(f'{name} split differs from archived P10 or B1')
        sources = {base / 'hdn-arms/test-scores.npz': {'HDN': 'HDN', 'P10': 'P10'},
                   base / 'rise-b1/test-scores.npz': {'B1': 'RISE-B1'}}
    return train, test, seed, sources


def inner_validation(train, seed):
    """Reserve cold drugs inside training because the archived validation is warm."""
    drugs = sorted(drug_ids(train))
    rng = np.random.default_rng([31413, seed])
    held = rng.choice(drugs, round(.15 * len(drugs)), replace=False)
    head, tail = train.ID1.isin(held), train.ID2.isin(held)
    bank = train.loc[~(head | tail)]
    known = drug_ids(bank)
    valid = train.loc[(head & train.ID2.isin(known)) | (tail & train.ID1.isin(known))]
    return bank, valid


def aligned_scores(sources, test, frame):
    identities = dict(row=test.index, y=test.Y, head=test.ID1, tail=test.ID2, cold_drug=frame.drug, group=frame.group)
    result = {}
    for path, keys in sources.items():
        with np.load(path) as source:
            for key, values in identities.items():
                if key in source or key in ('row', 'y'):
                    np.testing.assert_array_equal(source[key], values, err_msg=f'{path.name} {key}')
            result.update({name: source[key] for name, key in keys.items()})
    return result


def rise_fingerprints(tab, rows):
    raw = pd.read_csv(tab, sep='\t', usecols=['ID1', 'ID2', 'X1', 'X2']).loc[rows.index]
    structures = {}
    for ids, smiles in (('ID1', 'X1'), ('ID2', 'X2')):
        structures.update(raw.drop_duplicates(ids).set_index(ids)[smiles].to_dict())
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    with rdBase.BlockLogs():
        return {drug: generator.GetFingerprint(Chem.MolFromSmiles(smiles))
                for drug, smiles in structures.items()}


def rise_vote(train, query, fps):
    """Use B1's own training bank, reference selection and fixed-vote evaluator."""
    from numba import config

    # ReferenceGraph uses NumPy. Its data-module import also registers unrelated KG kernels.
    with patch.object(config, 'DISABLE_JIT', 1):
        from ddi86_reference import ReferenceGraph

    drugs = sorted(drug_ids(train) | drug_ids(query))
    names = dict(zip(drugs, range(len(drugs))))
    known = np.array(sorted(names[d] for d in drug_ids(train)))
    known_fps = [fps[drugs[i]] for i in known]
    similarity = np.zeros((len(drugs), len(drugs)), dtype=np.float32)
    similarity[:, known] = [DataStructs.BulkTanimotoSimilarity(fps[d], known_fps) for d in drugs]

    def codes(rows):
        return rows.ID1.map(names).to_numpy() * len(drugs) + rows.ID2.map(names).to_numpy()

    # The first columns are event indicators when the two projection widths are zero.
    graph = ReferenceGraph(codes(train), train.Y.to_numpy(), similarity,
                           np.empty((len(drugs), 0), dtype=np.float32), np.empty((N_CLASSES, 0), dtype=np.float32))
    unique, inverse = np.unique(codes(query), return_inverse=True)
    refs, strength = graph.query_edges(unique)
    features = np.vstack((np.zeros_like(graph.features[:1]), graph.features))
    context = SimpleNamespace(node_features=torch.from_numpy(features))
    counts = np.bincount(train.Y, minlength=N_CLASSES)
    # B1's archived context stores affinities as half precision before voting.
    return fixed_vote(context, torch.from_numpy((refs + 1)[inverse]),
                      torch.from_numpy(strength[inverse].astype(np.float16)), counts, 0)


def p10_fusion(backoff, fixed, chemical, target, fusion):
    with_target = fuse(backoff, fixed['target_knn'], target, fusion['target']['weight'])
    return fuse(with_target, fixed['morgan_knn'], chemical & ~target, fusion['chemical']['weight'])


def select_baselines(bank, valid, fps, sizes, targets, rise_fps, fusion):
    frame, _ = group_test_drugs(bank, valid, fps, sizes)
    retrieval = Retrieval(bank, frame, fps, targets)
    scores = {}

    def record(name, p, setting):
        value = f1_score(valid.Y, p.argmax(axis=1), labels=EVENTS, average='macro', zero_division=0)
        scores.setdefault(name, {})[setting] = value

    record('partner_vote', retrieval.prior, 0)
    fixed, (chemical, target) = retrieval.knn(K)
    record('p10_lookup', fixed['target_then_morgan_knn'], 0)
    record('p10_prior_backoff', p10_fusion(retrieval.prior, fixed, chemical, target, fusion), 0)
    for k in K_GRID:
        votes = fixed if k == K else retrieval.knn(k)[0]
        for name, p in votes.items():
            record(name, p, k)
    for hops, arms in retrieval.diffusion(WALK_LENGTHS).items():
        for name, p in arms.items():
            record(name, p, hops)
        smoothed = p10_fusion(arms['target_then_morgan_propagation'], fixed, chemical, target, fusion)
        record('p10_diffusion_backoff', smoothed, hops)
    if rise_fps is not None:
        record('rise_train_vote', rise_vote(bank, valid, rise_fps), 0)
    settings = {name: max(grid, key=grid.get) for name, grid in scores.items()}
    winners = {name: scores[name][setting] for name, setting in settings.items()}
    return dict(rows=len(valid), bank_rows=len(bank), cold_drugs=frame.drug.nunique(),
                bank_row_sha256=row_hash(bank), validation_row_sha256=row_hash(valid),
                grid_macro_f1=scores, settings=settings, best_knn=max(KNNS, key=winners.get),
                best_nonparametric=max(winners, key=winners.get))


def score_baselines(retrieval, selected, fusion, *, with_support=False):
    settings = selected['settings']
    knns = {k: retrieval.knn(k) for k in sorted({K, *(settings[name] for name in KNNS)})}
    fixed, (chemical, target) = knns[K]
    steps = {settings[name] for name in (*PROPAGATION, 'p10_diffusion_backoff')}
    walks, support = retrieval.diffusion(steps, with_support=True)
    diffusion = walks[settings['p10_diffusion_backoff']]['target_then_morgan_propagation']
    predicted = dict(partner_vote=retrieval.prior, p10_lookup=fixed['target_then_morgan_knn'],
                     p10_prior_backoff=p10_fusion(retrieval.prior, fixed, chemical, target, fusion),
                     p10_diffusion_backoff=p10_fusion(diffusion, fixed, chemical, target, fusion))
    predicted.update({name: knns[settings[name]][0][name] for name in KNNS})
    predicted.update({name: walks[settings[name]][name] for name in PROPAGATION})
    result = predicted, fixed, chemical, target
    if with_support:
        return (*result, support[settings['target_then_morgan_propagation']]['target_then_morgan_propagation'])
    return result


def evaluate(frame, y, predictions, train_counts, selected, target, chemical, seed, replicates, device):
    drugs, clusters = np.unique(frame.drug, return_inverse=True)
    rng = np.random.default_rng([4078, seed])
    weights = np.vstack((np.ones(len(drugs)), rng.exponential(size=(replicates, len(drugs)))))
    group = frame.group.to_numpy()
    tail_events = train_counts <= np.quantile(train_counts, .25)
    masks = {'all': np.ones(len(y), bool), 'G1': group == 'G1', 'G2': group == 'G2', 'G3': group == 'G3',
             'target_neighbor': target, 'no_target_neighbor': ~target, 'G3_no_target': (group == 'G3') & ~target,
             'chemical_fallback': chemical & ~target, 'no_retrieval_neighbor': ~(target | chemical)}
    comparisons = [('P10', 'p10_lookup'), ('P10', selected['best_knn']), ('P10', selected['best_nonparametric']),
                   ('P10', 'p10_prior_backoff'), ('P10', 'p10_diffusion_backoff'),
                   ('P10', 'HDN'), ('HDN', selected['best_knn'])]
    if 'B1' in predictions:
        comparisons += [('B1', 'rise_train_vote'), ('B1', selected['best_knn']),
                        ('B1', selected['best_nonparametric'])]
    comparisons = sorted(set(comparisons))
    result = {}
    for name, mask in (*masks.items(), ('tail_events', masks['all'])):
        if not mask.any():
            continue
        labels, codes = y[mask], clusters[mask]
        observed = np.unique(labels)
        events = EVENTS if name == 'all' else (EVENTS[tail_events] if name == 'tail_events' else observed)
        targets = labels[:, None] == EVENTS
        counts = lambda votes: weights @ cluster_counts(codes, votes, len(drugs), N_CLASSES)
        support = counts(labels)
        metrics, draw_f1, draw_ap, cached_ap = {}, {}, {}, {}
        for arm, p in predictions.items():
            probability = p[mask]
            guess = probability.argmax(axis=1)
            hit = guess == labels
            correct = weights @ cluster_counts(codes[hit], labels[hit], len(drugs), N_CLASSES)
            total = support + counts(guess)
            per_class_f1 = np.divide(2 * correct, total, out=np.zeros_like(correct), where=total > 0)
            draw_f1[arm] = per_class_f1[:, events].mean(axis=1)
            ap_events = np.intersect1d(events, observed)
            ap = average_precision_score(targets[:, ap_events], probability[:, ap_events], average=None)
            metrics[arm] = dict(macro_f1=draw_f1[arm][0], macro_ap=np.sum(ap) / len(events),
                                accuracy=np.mean(hit) if name != 'tail_events' else np.mean(hit[tail_events[labels]]))
            if name == 'all' and any(arm in pair for pair in comparisons):
                if id(p) not in cached_ap:
                    draws = metric_draws(labels, probability, codes, weights, observed, None, device)
                    cached_ap[id(p)] = draws[:, 1] * (len(observed) / N_CLASSES)
                draw_ap[arm] = cached_ap[id(p)]
                np.testing.assert_allclose(draw_ap[arm][0], metrics[arm]['macro_ap'], atol=2e-6, rtol=0)
        differences = {}
        for left, right in comparisons:
            delta = 100 * (draw_f1[left] - draw_f1[right])
            ap_point = 100 * (metrics[left]['macro_ap'] - metrics[right]['macro_ap'])
            ap_diff = (100 * (draw_ap[left][1:] - draw_ap[right][1:])) if name == 'all' else []
            differences[f'{left}_minus_{right}'] = dict(macro_f1=interval(delta[0], delta[1:]),
                                                        macro_ap=interval(ap_point, ap_diff))
        included = tail_events[labels] if name == 'tail_events' else np.ones(len(labels), bool)
        result[name] = dict(rows=int(included.sum()), cold_drugs=len(np.unique(codes[included])),
                            events=(events + 1).tolist(), metrics=metrics, differences_pp=differences)
    return result


def run(args):
    sys.path.insert(0, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    tab = SA_DDI / 'data/drugbank.tab'
    drug_cache = SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl'
    split_lock = read_json(P10 / 'split-lock.json')
    source = fingerprint(tab)
    if source['sha256'] != split_lock['source_data_sha256']:
        raise ValueError('DrugBank table differs from the frozen P10 source')
    mechanism = split_lock['mechanism_files']
    channels, bio_source, _ = bio2rdf(Path(mechanism[0]['path']).parent)
    if bio_source['files'] != mechanism:
        raise ValueError('Bio2RDF source differs from the frozen P10 source')
    targets = channels['bio2rdf_target']['profiles']
    fusion = read_json(P10 / 'fusion-lock.json')
    rows, _, _ = load_drug_type_data(tab, drug_cache)
    fps, sizes = chemistry(drug_ids(rows))
    rise_fps = rise_fingerprints(tab, rows) if any(name != 'p10-confirmation' for name in args.cohorts) else None
    if rise_fps is not None:
        sys.path.insert(0, str(RISE))
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    device = 'cpu' if device == 'auto' else device
    for name in args.cohorts:
        start = perf_counter()
        if name == 'p10-confirmation':
            locked, _ = locked_partition(P10)
            train, test = locked['train'], locked['test']
            bank, valid = train, locked['cold_validation']
            sources = {P10 / 'test-scores.npz': {'HDN': 'hdn', 'P10': 'fixed_fallback',
                                                'archived_p10_lookup': 'target_retrieval'}}
            seed, vote_fps = 0, None
        else:
            train, test, seed, sources = original_data(name, rows, split_single_cold_drug_types)
            bank, valid = inner_validation(train, seed)
            vote_fps = rise_fps
        print(f'{name} tuning on {len(valid):,} cold rows and evaluating {len(test):,} test rows', flush=True)
        selected = select_baselines(bank, valid, fps, sizes, targets, vote_fps, fusion)
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        protocol = dict(cohort=name, seed=seed, data=source, targets=mechanism, replicates=args.replicates,
                        evaluator=fingerprint(Path(__file__)),
                        retrieval=fingerprint(Path(__file__).with_name('nonparametric_ddi86.py')),
                        train_rows=len(train), train_row_sha256=row_hash(train), test_row_sha256=row_hash(test),
                        archives=[fingerprint(path) for path in sources], validation=selected,
                        fusion_weights={channel: fusion[channel]['weight'] for channel in ('target', 'chemical')},
                        graph=dict(k=GRAPH_K, training_hops=WALK_LENGTHS, walk_decay=WALK_DECAY),
                        temporal_status='Frozen DDI source has no per-event dates; train-only static vote.')
        write_json(out / 'protocol.json', protocol)
        tuning_seconds = perf_counter() - start
        print(f'{name} validation selected {selected["settings"]}; best {selected["best_nonparametric"]}', flush=True)

        frame, _ = group_test_drugs(train, test, fps, sizes)
        archived = aligned_scores(sources, test, frame)
        retrieval = Retrieval(train, frame, fps, targets)
        predictions, fixed, chemical, target = score_baselines(retrieval, selected, fusion)
        rebuilt = p10_fusion(archived['HDN'], fixed, chemical, target, fusion)
        np.testing.assert_allclose(rebuilt, archived['P10'], atol=1e-7, rtol=0)
        if 'archived_p10_lookup' in archived:
            np.testing.assert_allclose(predictions['p10_lookup'], archived.pop('archived_p10_lookup'), atol=1e-12, rtol=0)
        if vote_fps is not None:
            vote = rise_vote(train, test, vote_fps)
            if 'rise_train_vote' in archived:
                np.testing.assert_array_equal(vote, archived['rise_train_vote'])
            archived['rise_train_vote'] = vote
        predictions.update(archived)
        for p in predictions.values():
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=2e-6, rtol=0)
        prediction_seconds = perf_counter() - start - tuning_seconds
        counts = np.bincount(train.Y, minlength=N_CLASSES)
        results = evaluate(frame, test.Y.to_numpy(), predictions, counts, selected, target, chemical,
                           seed, args.replicates, device)
        scores = out / 'test-scores.npz'
        pending = out / 'test-scores.pending.npz'
        np.savez_compressed(pending, row=test.index, y=test.Y, head=test.ID1.to_numpy(dtype=str),
                            tail=test.ID2.to_numpy(dtype=str), cold_drug=frame.drug.to_numpy(dtype=str),
                            group=frame.group.to_numpy(dtype=str), target_neighbor=target, morgan_neighbor=chemical,
                            **predictions)
        pending.replace(scores)
        write_json(out / 'results.json', dict(cohort=name, validation=selected, metrics=results,
                                             tuning_seconds=tuning_seconds, prediction_seconds=prediction_seconds,
                                             score_archive=fingerprint(scores)))
        print(f'{name} completed in {perf_counter() - start:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohorts', choices=SCOPES, nargs='+', default=SCOPES)
    parser.add_argument('--out', type=Path, default=ARCHIVE / 'nonparametric-baselines')
    parser.add_argument('--replicates', type=int, default=1000)
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error('--replicates must be positive')
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args)


if __name__ == '__main__':
    main()

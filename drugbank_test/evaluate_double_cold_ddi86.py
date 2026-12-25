"""Compare frozen learned scores and train-only baselines for both-unseen DDI86 pairs."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids
from audit_p4_scaffold_robustness import audit_pairs
from audit_p83_label_transfer import K
from double_cold_retrieval import PairRetrieval
from evaluate_nonparametric_ddi86 import KNNS, P10, PROPAGATION, p10_fusion
from nonparametric_ddi86 import GRAPH_K, K_GRID, WALK_DECAY, WALK_LENGTHS
from p14_aligned_metrics import metric_draws
from p1_group_metrics import N_CLASSES, interval
from p8_mechanism_sources import bio2rdf, fingerprint
from replay_double_cold_rise import ARCHIVE, OUTPUT, SEEDS
from train_ddi86 import GRAPH_CACHE, SA_DDI, CollateDrugPairs, HDN_DDI, audit_split, load_graphs, make_loader, run_batches
from train_frozen_rise_b1 import read_json
from train_p10_confirmation import row_hash
from run_frozen_three_seeds import save


def validation_split(train, seed):
    drugs = sorted(drug_ids(train))
    rng = np.random.default_rng([31413, seed])
    held = rng.choice(drugs, round(.25 * len(drugs)), replace=False)
    cold = train[['ID1', 'ID2']].isin(held)
    return train.loc[~cold.any(axis=1)], train.loc[cold.all(axis=1)]


def select(retrieval, y, fusion):
    events = np.unique(y)
    results = {}

    def score(name, p, value):
        results.setdefault(name, {})[value] = f1_score(y, p.argmax(1), labels=events,
                                                     average='macro', zero_division=0)

    votes, (chemical, target) = retrieval.knn(K_GRID)
    for k, arms in votes.items():
        for name, p in arms.items():
            score(name, p, k)
    for step, arms in retrieval.diffusion(WALK_LENGTHS).items():
        for name, p in arms.items():
            score(name, p, step)
        matched = p10_fusion(arms['target_then_morgan_propagation'], votes[K], chemical, target, fusion)
        score('p10_diffusion_backoff', matched, step)
    selected = {arm: max(values, key=values.get) for arm, values in results.items()}
    return dict(settings=selected, grid_macro_f1=results,
                best_knn=max(KNNS, key=lambda arm: results[arm][selected[arm]]))


def frozen_hdn(checkpoint, test, device, batch_size):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = HDN_DDI(**state['model_args']).to(device)
    model.load_state_dict(state['state_dict'])
    collate = CollateDrugPairs(*load_graphs(GRAPH_CACHE, drug_ids(test)))
    _, probabilities, labels = run_batches(model, make_loader(test, collate, batch_size),
                                          torch.nn.CrossEntropyLoss(), device)
    np.testing.assert_array_equal(labels, test.Y)
    return probabilities


def predict(retrieval, selected, hdn, fusion):
    settings = selected['settings']
    votes, (chemical, target) = retrieval.knn(sorted({K, *(settings[arm] for arm in KNNS)}))
    walks = retrieval.diffusion(sorted({settings[arm] for arm in (*PROPAGATION, 'p10_diffusion_backoff')}))
    diffused = walks[settings['p10_diffusion_backoff']]['target_then_morgan_propagation']
    prior = np.broadcast_to(retrieval.prior, hdn.shape)
    predictions = {arm: votes[settings[arm]][arm] for arm in KNNS}
    predictions.update({arm: walks[settings[arm]][arm] for arm in PROPAGATION})
    predictions.update(HDN=hdn, train_prior=prior, p10_lookup=votes[K]['target_then_morgan_knn'],
                       p10_prior_backoff=p10_fusion(prior, votes[K], chemical, target, fusion),
                       p10_diffusion_backoff=p10_fusion(diffused, votes[K], chemical, target, fusion),
                       P10_pair=p10_fusion(hdn, votes[K], chemical, target, fusion))
    return predictions, chemical, target


def pair_weights(test, seed, replicates):
    drugs, codes = np.unique(test[['ID1', 'ID2']].to_numpy(dtype=str), return_inverse=True)
    unordered, index = np.unique(np.sort(codes.reshape(-1, 2), axis=1), axis=0, return_inverse=True)
    rng = np.random.default_rng([4078, seed])
    draws = rng.exponential(size=(replicates, len(drugs)))
    head, tail = unordered.T
    weights = draws[:, head]
    different = head != tail
    weights[:, different] *= draws[:, tail[different]]
    return index, np.vstack((np.ones(len(unordered)), weights))


def points(y, p, events):
    guess = p.argmax(1)
    return dict(macro_f1=f1_score(y, guess, labels=events, average='macro', zero_division=0),
                macro_ap=float(np.mean([average_precision_score(y == event, p[:, event]) for event in events])),
                accuracy=float(np.mean(guess == y)))


def compare(test, predictions, selected, pair_group, seed, replicates, device):
    y = test.Y.to_numpy()
    best = selected['best_knn']
    contrasts = [('P10_pair', best), ('P10_pair', 'p10_lookup'), ('P10_pair', 'p10_prior_backoff'),
                 ('P10_pair', 'p10_diffusion_backoff'), ('P10_pair', 'HDN'),
                 ('B1', 'B1_vote'), ('B1', best)]
    scopes = {'all': np.ones(len(test), bool), **{f'G3_endpoints_{n}': pair_group == n for n in range(3)}}
    ids, weights = pair_weights(test, seed, replicates)
    sections = {}
    for name, mask in scopes.items():
        if not mask.any():
            continue
        labels, cluster = y[mask], ids[mask]
        events = np.unique(labels)
        metrics = {arm: points(labels, p[mask], events) for arm, p in predictions.items()}
        sections[name] = dict(rows=int(mask.sum()), drug_pairs=len(np.unique(cluster)),
                              events=(events + 1).tolist(), metrics=metrics)
        if name != 'all':
            continue
        used = {arm for pair in contrasts for arm in pair}
        draws = {arm: metric_draws(labels, predictions[arm][mask], cluster, weights, events, None, device)[:, :2]
                 for arm in used}
        for arm, bootstrap in draws.items():
            np.testing.assert_allclose(bootstrap[0], [metrics[arm][m] for m in ('macro_f1', 'macro_ap')],
                                       atol=2e-6, rtol=0)
        differences = {}
        for left, right in contrasts:
            delta = (draws[left] - draws[right]) * 100
            differences[f'{left}_minus_{right}'] = {metric: interval(delta[0, j], delta[1:, j])
                                                   for j, metric in enumerate(('macro_f1', 'macro_ap'))}
        sections[name]['differences_pp'] = differences
    return sections


def run(out, replicates):
    sys.path.insert(0, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    tab = SA_DDI / 'data/drugbank.tab'
    lock = read_json(P10 / 'split-lock.json')
    source = fingerprint(tab)
    if source['sha256'] != lock['source_data_sha256']:
        raise ValueError('DrugBank rows differ from the P10 data source')
    files = lock['mechanism_files']
    profiles, bio_source, _ = bio2rdf(Path(files[0]['path']).parent)
    if files != bio_source['files']:
        raise ValueError('Mechanism files differ from the archived target source')
    targets = profiles['bio2rdf_target']['profiles']
    fusion = read_json(P10 / 'fusion-lock.json')
    rows, _, _ = load_drug_type_data(tab, SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    fps, _ = chemistry(drug_ids(rows))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    summary = {}
    for seed in SEEDS:
        case = out / f'seed-{seed}'
        rise_path = case / 'rise-scores.npz'
        seed_root = ARCHIVE / f'seed-{seed}'
        folder, = (seed_root / 'hdn').glob(f'run-*/seed-{seed}')
        recorded = read_json(folder / 'split.json')
        splits, audit = split_single_cold_drug_types(rows, seed)
        if audit_split(splits, audit) != recorded:
            raise ValueError(f'Seed {seed} split differs from the frozen checkpoints')
        train, warm, single = splits
        test, counts = audit_pairs(rows, train, warm, single, recorded)
        with np.load(rise_path) as rise:
            for name, field in (('row', test.index), ('y', test.Y), ('head', test.ID1), ('tail', test.ID2)):
                np.testing.assert_array_equal(rise[name], field)
            rise_scores = {name: rise[name] for name in ('B1', 'B1_vote')}
            rise_coverage = rise['covered']

        bank, validation = validation_split(train, seed)
        print(f'Seed {seed}: {len(validation):,} double-cold validation and {len(test):,} test rows', flush=True)
        selected = select(PairRetrieval(bank, validation, fps, targets), validation.Y.to_numpy(), fusion)
        case.mkdir(parents=True, exist_ok=True)
        checkpoint = folder / 'best.pt'
        protocol = dict(seed=seed, source=source, mechanism=files, frozen_split=fingerprint(folder / 'split.json'),
                        hdn_checkpoint=fingerprint(checkpoint), rise_scores=fingerprint(rise_path),
                        train_row_sha256=row_hash(train), test_row_sha256=row_hash(test),
                        validation_row_sha256=row_hash(validation), validation_bank_row_sha256=row_hash(bank),
                        validation_rows=len(validation), validation_bank_rows=len(bank), selected=selected,
                        graph=dict(k=GRAPH_K, hops=WALK_LENGTHS, decay=WALK_DECAY),
                        fusion_weights={channel: fusion[channel]['weight'] for channel in ('target', 'chemical')},
                        replicates=replicates, scripts=[fingerprint(Path(__file__)),
                                                       fingerprint(Path(__file__).with_name('double_cold_retrieval.py'))])
        save(case / 'protocol.json', protocol)

        hdn = frozen_hdn(checkpoint, test, device, read_json(folder.parent / 'config.json')['evaluation_batch_size'])
        retrieval = PairRetrieval(train, test, fps, targets)
        predictions, chemical, target = predict(retrieval, selected, hdn, fusion)
        predictions.update(rise_scores)
        for name, p in predictions.items():
            if p.shape != (len(test), N_CLASSES) or not np.isfinite(p).all() or (p < 0).any():
                raise ValueError(f'Invalid probabilities for {name}')
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6, rtol=0)
        weakest = retrieval.direct['morgan'].max(axis=1) < .40
        weak_pairs = weakest[retrieval.queries].sum(axis=1)[retrieval.repeat]
        sections = compare(test, predictions, selected, weak_pairs, seed, replicates, device)
        pending = case / 'test-scores.pending.npz'
        archive = case / 'test-scores.npz'
        np.savez_compressed(pending, row=test.index, y=test.Y, head=test.ID1.to_numpy(dtype=str),
                            tail=test.ID2.to_numpy(dtype=str), g3_endpoints=weak_pairs, pair_target=target,
                            pair_morgan=chemical, b1_covered=rise_coverage, **predictions)
        pending.replace(archive)
        result = dict(cohort=counts, rows=len(test), test_row_sha256=row_hash(test), selected=selected,
                      evidence=dict(target=int(target.sum()), chemical=int(chemical.sum()),
                                    b1=int(rise_coverage.sum())), metrics=sections, scores=fingerprint(archive))
        save(case / 'results.json', result)
        summary[str(seed)] = result
        print(f'Seed {seed}: completed all arms', flush=True)
    events = sorted(set.intersection(*(set(r['metrics']['all']['events']) for r in summary.values())))
    common = {}
    for seed in SEEDS:
        with np.load(out / f'seed-{seed}/test-scores.npz') as scores:
            common[str(seed)] = {arm: points(scores['y'], scores[arm], np.asarray(events) - 1)
                                 for arm in summary[str(seed)]['metrics']['all']['metrics']}
    save(out / 'summary.json', dict(seeds=list(SEEDS), double_cold=summary, common_events=events,
                                    common_event_metrics=common))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--replicates', type=int, default=1000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error('--replicates must be positive')
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.out.resolve(), args.replicates)

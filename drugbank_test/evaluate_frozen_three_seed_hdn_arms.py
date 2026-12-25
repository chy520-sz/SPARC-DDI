"""Evaluate fixed P8.4, P10 and CSK-C0 on the same test rows as a trained HDN."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import DataStructs

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs, load_frozen
from audit_p42_repeat import read_json
from audit_p83_label_transfer import K, mechanism_matrix, partner_index
from audit_p84_fusion import fuse
from p10_neighbor_votes import top_weights
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import GRAPH_BLOB, GRAPH_CACHE, audit_split, write_json


SOURCE = Path(__file__).resolve().parent
ARCHIVE = SOURCE.parent / 'save' / 'ddi86'
P84 = ARCHIVE / 'p8-mechanism' / 'fusion-confirmation'
P10 = ARCHIVE / 'p10-relation-transfer' / 'seed-0'
CSK = ARCHIVE / 'csk-kg-transformer' / 'seed-0'


def sha256(path):
    return fingerprint(path)['sha256']


def check_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'{path} differs from its archived SHA-256')


def load_locks():
    records = {
        'p84_protocol': P84 / 'protocol.json',
        'p84_calibration': P84 / 'calibration.json',
        'p10_split': P10 / 'split-lock.json',
        'p10_protocol': P10 / 'protocol.json',
        'p10_fusion': P10 / 'fusion-lock.json',
        'csk_protocol': CSK / 'protocol.json',
    }
    saved = {key: read_json(path) for key, path in records.items()}
    p84, p84_calibration = saved['p84_protocol'], saved['p84_calibration']
    p10, p10_fusion = saved['p10_protocol'], saved['p10_fusion']
    p10_split, csk = saved['p10_split'], saved['csk_protocol']

    check_hash(records['p84_protocol'], p84_calibration['protocol_sha256'])
    check_hash(records['p84_protocol'], p10_split['historical_protocol_sha256'])
    comparison = read_json(P84 / 'comparison.json')
    check_hash(records['p84_calibration'], comparison['calibration_sha256'])
    check_hash(records['p10_split'], p10['split_sha256'])
    check_hash(records['p10_split'], p10_fusion['split_sha256'])
    check_hash(records['p10_split'], csk['p10_split'])
    check_hash(records['p10_protocol'], p10_fusion['protocol_sha256'])
    check_hash(records['p10_fusion'], csk['p10_fusion'])
    if p84['retrieval']['k'] != K or p10['candidate_k_per_channel'] != K:
        raise ValueError('Archived P8.4 and P10 retrieval K must match the implementation')
    if p84['baseline']['model_args'] != p10_split['baseline']['model_args']:
        raise ValueError('Archived P8.4 and P10 HDN architectures differ')
    if p84_calibration['calibration_row_sha256'] != p84['split']['row_index_sha256']['cold_validation']:
        raise ValueError('Archived P8.4 calibration used different cold-validation rows')

    model_hashes = csk['hdn']['hdn_code']
    p10_hashes = p10['model_source_hashes']
    for filename in ('audit_p83_label_transfer.py', 'audit_p84_fusion.py',
                     'p10_neighbor_votes.py', 'p8_mechanism_sources.py'):
        check_hash(SOURCE / filename, p10_hashes[filename])
    check_hash(SOURCE / 'audit_p83_label_transfer.py', p84_calibration['retrieval_sha256'])
    check_hash(SOURCE / 'audit_p84_fusion.py', p84_calibration['evaluator_sha256'])
    for filename, expected in model_hashes.items():
        check_hash(SOURCE / filename, expected)

    files = p10_split['mechanism_files']
    if files != p84['mechanism_files'] or files != csk['sources']['bio2rdf']:
        raise ValueError('The archived methods do not share the same Bio2RDF files')
    channels, source, _ = bio2rdf(Path(files[0]['path']).parent)
    if source['files'] != files:
        raise ValueError('Current Bio2RDF files differ from the model locks')

    weights = {
        'p84_target': p84_calibration['weights']['E']['weight'],
        'p10_target': p10_fusion['target']['weight'],
        'p10_chemical': p10_fusion['chemical']['weight'],
    }
    if weights != {'p84_target': .90, 'p10_target': .75, 'p10_chemical': .85}:
        raise ValueError('P8.4 E and P10 fusion weights differ from the frozen settings')
    provenance = dict(locks={key: fingerprint(path) for key, path in records.items()},
                      bio2rdf=files, fitted_weights=weights, neighbors=K,
                      csk_c0='Exact P10 fixed-fallback probabilities')
    return channels['bio2rdf_target']['profiles'], p10_split, provenance


def fixed_votes(frame, train, fingerprints, profiles):
    """Retrieve the two fixed channels from same-partner, same-role training rows."""
    reference = sorted(drug_ids(train))
    cold = sorted(frame.drug.unique())
    if set(cold) & set(reference):
        raise ValueError('A held-out drug appeared among the retrieval references')
    cold_indices = {drug: index for index, drug in enumerate(cold)}
    reference_fps = [fingerprints[drug] for drug in reference]
    chemical = np.asarray([DataStructs.BulkTanimotoSimilarity(fingerprints[drug], reference_fps)
                           for drug in cold])
    target, _, _ = mechanism_matrix(cold, reference, profiles)
    similarities = (chemical, np.nan_to_num(target))
    neighbors = partner_index(train, reference)
    votes = np.zeros((len(frame), 2, 86), dtype=np.float64)
    active = np.zeros((len(frame), 2), dtype=bool)
    for key, offsets in frame.groupby(['partner', 'cold_role'], sort=False).indices.items():
        if key not in neighbors:
            continue
        candidates, distributions = neighbors[key]
        query = [cold_indices[drug] for drug in frame.drug.iloc[offsets]]
        selection = np.ix_(query, candidates)
        for channel, similarity in enumerate(similarities):
            weights = top_weights(similarity[selection])
            active[offsets, channel] = weights.any(axis=1)
            votes[offsets, channel] = weights @ distributions
    np.testing.assert_allclose(votes.sum(axis=2), active, atol=1e-12, rtol=0)
    return votes, active


def frozen_predictions(hdn, votes, active, weights):
    chemical, target = active.T
    chemical_fallback = chemical & ~target
    p84 = fuse(hdn, votes[:, 1], target, weights['p84_target'])
    p10 = fuse(hdn, votes[:, 1], target, weights['p10_target'])
    p10[chemical_fallback] = ((1 - weights['p10_chemical']) * hdn[chemical_fallback]
                              + weights['p10_chemical'] * votes[chemical_fallback, 0])
    np.testing.assert_array_equal(p84[~target], hdn[~target])
    no_neighbor = ~(target | chemical_fallback)
    np.testing.assert_array_equal(p10[no_neighbor], hdn[no_neighbor])
    predictions = {'HDN': hdn, 'P8.4': p84, 'P10': p10, 'CSK-C0': p10}
    for probability in predictions.values():
        np.testing.assert_allclose(probability.sum(axis=1), 1, atol=2e-6, rtol=0)
    return predictions, target, chemical_fallback


def evaluate(hdn_run, seed, out):
    config_path = hdn_run / 'config.json'
    config = read_json(config_path)
    if (seed not in config['seeds'] or config['smoke_test'] or config['audit_only']
            or not config['save_scores'] or config['training_loss'] != 'ce'):
        raise ValueError('Expected a completed full-data HDN CE run with saved row scores for this seed')
    if Path(config['graphs']).resolve() != GRAPH_CACHE.resolve():
        raise ValueError('Expected HDN scores from the official graph cache')
    seed_dir = hdn_run / f'seed-{seed}'
    split_path, checkpoint_path = seed_dir / 'split.json', seed_dir / 'best.pt'
    score_path, metrics_path = seed_dir / 'test-scores.npz', seed_dir / 'metrics.json'
    archived_hdn = read_json(metrics_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    profiles, split_lock, provenance = load_locks()
    if (checkpoint['model_args'] != split_lock['baseline']['model_args']
            or checkpoint['epoch'] != archived_hdn['best_epoch'] or archived_hdn['seed'] != seed):
        raise ValueError('HDN checkpoint architecture, seed or selected epoch differs from the run')

    sa_ddi = Path(config['sa_ddi_dir'])
    source, drug_cache = sa_ddi / 'data/drugbank.tab', sa_ddi / 'data/preprocessed/drugbank/drug_data.pkl'
    check_hash(sa_ddi / 'dataset.py', config['split_source_sha256'])
    check_hash(source, split_lock['source_data_sha256'])
    sys.path.insert(0, str(sa_ddi))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    from metrics import compute_type_metrics

    rows, _, skipped = load_drug_type_data(source, drug_cache)
    if (len(rows), skipped) != (config['usable_rows'], config['skipped_rows']):
        raise ValueError('Loaded DrugBank rows differ from the HDN training run')
    splits, source_audit = split_single_cold_drug_types(rows, seed)
    split = audit_split(splits, source_audit)
    if split != read_json(split_path):
        raise ValueError('Recreated train, validation or test rows differ from the HDN run')
    train, _, test = splits
    labels = test.Y.to_numpy()
    hdn = load_frozen(score_path, test)
    for metric, value in compute_type_metrics(hdn, labels).items():
        np.testing.assert_allclose(value, archived_hdn['test'][metric], atol=1e-12, rtol=0)

    fingerprints, sizes = chemistry(drug_ids(train) | drug_ids(test))
    frame, _ = group_test_drugs(train, test, fingerprints, sizes)
    votes, active = fixed_votes(frame, train, fingerprints, profiles)
    predictions, target, chemical = frozen_predictions(hdn, votes, active, provenance['fitted_weights'])
    metrics = {name: compute_type_metrics(probability, labels) for name, probability in predictions.items()}
    provenance.update(
        hdn_inputs={path.name: fingerprint(path) for path in
                    (config_path, split_path, checkpoint_path, score_path, metrics_path)},
        dataset={path.name: fingerprint(path) for path in (source, drug_cache, sa_ddi / 'dataset.py')},
        graph_git_blob=GRAPH_BLOB,
        evaluation_source=fingerprint(Path(__file__)),
    )
    result = dict(seed=seed, rows=len(test), split_sizes=split['split_sizes'],
                  row_index_sha256=split['row_index_sha256']['test'], best_epoch=checkpoint['epoch'],
                  routes=dict(target=int(target.sum()), chemical_fallback=int(chemical.sum()),
                              p10_hdn_only=int((~target & ~chemical).sum()), p84_hdn_only=int((~target).sum())),
                  metrics=metrics, provenance=provenance)

    out.mkdir(parents=True, exist_ok=True)
    scores, report = out / 'test-scores.npz', out / 'metrics.json'
    if report.exists():
        existing = read_json(report)
        check_hash(scores, existing['scores_sha256'])
        del existing['scores_sha256']
        if existing != result:
            raise ValueError(f'{report} already contains different inputs or results')
        return metrics
    pending_scores = scores.with_suffix('.pending.npz')
    np.savez_compressed(pending_scores, row=test.index.to_numpy(), y=labels,
                        head=test.ID1.to_numpy(dtype=str), tail=test.ID2.to_numpy(dtype=str),
                        group=frame.group.to_numpy(dtype=str), cold_drug=frame.drug.to_numpy(dtype=str),
                        target_available=target, chemical_fallback=chemical, **predictions)
    pending_scores.replace(scores)
    pending_report = report.with_suffix('.pending.json')
    write_json(pending_report, dict(**result, scores_sha256=sha256(scores)))
    pending_report.replace(report)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hdn-run', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    metrics = evaluate(args.hdn_run.resolve(), args.seed, args.out.resolve())
    print(f'Seed {args.seed}: {metrics}', flush=True)


if __name__ == '__main__':
    main()

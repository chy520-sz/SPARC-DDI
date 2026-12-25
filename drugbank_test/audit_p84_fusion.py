"""Lock cold-validation fusion weights and evaluate the untouched P8.4 confirmation cohort."""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs, load_frozen
from audit_p42_repeat import read_json
from audit_p4_scaffold_robustness import performance
from audit_p83_label_transfer import K, retrieve
from p14_aligned_metrics import METRIC_NAMES, metric_draws
from p1_group_metrics import N_CLASSES, interval
from p8_mechanism_sources import bio2rdf
from train_ddi86 import GRAPH_CACHE, HDN_DDI, CollateDrugPairs, load_graphs, make_loader, run_batches, write_json
from train_p84_confirmation import digest, load_cohorts, pair_keys


FUSED = {'C': 'A_chemical', 'D': 'D_target', 'E': 'B_target', 'F': 'C_enzyme'}
ARMS = ('A', 'B', *FUSED)
REFERENCES = ('A', 'B', 'C', 'D', 'F')


def fuse(base, votes, mask, weight):
    result = base.astype(np.float64, copy=True)
    result[mask] = (1-weight)*base[mask] + weight*votes[mask]
    return result


def fit_weights(hdn, votes, usable, labels, g3, grid):
    if not g3.any():
        raise ValueError('Cold validation has no G3 records')
    y = labels[g3]
    events = np.unique(y)
    base = hdn[g3]
    records = {}
    for arm, method in FUSED.items():
        right, mask = votes[method][g3], usable[method][g3]
        metrics = [float(f1_score(y, fuse(base, right, mask, weight).argmax(1), labels=events,
                                  average='macro', zero_division=0)) for weight in grid]
        best = int(np.argmax(metrics))
        records[arm] = dict(weight=grid[best], g3_macro_f1=metrics[best], grid_scores=metrics,
                            usable_g3_rows=int(mask.sum()))
    return records


def probabilities(hdn, votes, usable, weights):
    np.testing.assert_array_equal(usable['B_target'], usable['D_target'])
    results = {'A': hdn, 'B': votes['B_target']}
    for arm, method in FUSED.items():
        mask = usable[method]
        results[arm] = fuse(hdn, votes[method], mask, weights[arm]['weight'])
        np.testing.assert_array_equal(results[arm][~mask], hdn[~mask])
    return results


def infer(model, model_args, test, batch):
    predictor = HDN_DDI(**model_args).cuda()
    predictor.load_state_dict(torch.load(model, map_location='cpu', weights_only=True))
    collate = CollateDrugPairs(*load_graphs(GRAPH_CACHE, drug_ids(test)))
    loader = make_loader(test, collate, batch)
    _, probs, labels = run_batches(predictor, loader, torch.nn.CrossEntropyLoss(), 'cuda')
    np.testing.assert_array_equal(labels, test.Y)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=2e-6, rtol=0)
    return probs


def retrieval(train, test, fingerprints, sizes, profiles):
    frame, _ = group_test_drugs(train, test, fingerprints, sizes)
    votes, usable, *_ = retrieve(frame, train, fingerprints, profiles, g3_only=False)
    return frame, votes, usable


def coverage(usable, part, drugs):
    return {arm: dict(rows=int((usable[method] & part).sum()),
                      drugs=int(np.unique(drugs[usable[method] & part]).size)) for arm, method in FUSED.items()}


def evaluate(frame, labels, predictions, usable, replicates, seed, *, restrict=None):
    drugs = frame.drug.to_numpy(dtype=str)
    g3 = frame.group.eq('G3').to_numpy()
    all_rows = np.ones(len(frame), dtype=bool) if restrict is None else restrict
    strata = {'all': all_rows, 'G1': all_rows & frame.group.eq('G1').to_numpy(), 'G3': all_rows & g3,
              'G3_target_available': all_rows & g3 & usable['B_target']}
    results = {}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for name, mask in strata.items():
        if not mask.any():
            results[name] = dict(rows=0)
            continue
        y = labels[mask].copy()
        events = np.unique(y)
        held_out, cluster = np.unique(drugs[mask], return_inverse=True)
        rng = np.random.default_rng(seed)
        draws = np.vstack([np.ones(len(held_out)), rng.exponential(size=(replicates, len(held_out)))])
        scale = len(events)/N_CLASSES if name == 'all' else 1
        metrics, estimates = {}, {}
        for arm, probs in predictions.items():
            p = probs[mask]
            scores = performance(y, p)
            scores['macro_f1'] *= scale
            scores['macro_ap'] *= scale
            metrics[arm] = scores
            if replicates:
                sampled = metric_draws(y, p, cluster, draws, events, None, device)
                sampled[:, :2] *= scale
                np.testing.assert_allclose(sampled[0], [scores['macro_f1'], scores['macro_ap'],
                                                       1-scores['error_rate'], scores['mean_true_probability']], atol=5e-6)
                estimates[arm] = sampled
        comparisons = {}
        if replicates:
            for arm in REFERENCES:
                delta = 100 * (estimates['E']-estimates[arm])
                comparisons[f'E_minus_{arm}'] = {key: interval(delta[0, j], delta[1:, j])
                                                  for j, key in enumerate(METRIC_NAMES)}
        results[name] = dict(rows=int(mask.sum()), drugs=len(held_out), observed_events=len(events),
                             retrieval=coverage(usable, mask, drugs), metrics=metrics,
                             paired_differences_pp=comparisons)
    return results


def manifest_path(root, split, init):
    return (root if split == 0 else root/f'split-{split}')/f'init-{init}.json'


def diagnostics(development, cold_validation, p4_comparison, fingerprints, sizes, profiles, weights):
    validation_pairs = pair_keys(cold_validation).unique()
    records = {}
    for split, (cohorts, _) in enumerate(development):
        train, _, test = cohorts
        frame, votes, usable = retrieval(train, test, fingerprints, sizes, profiles)
        good = ~pair_keys(test).isin(validation_pairs)
        per_init = {}
        for init in (0, 1):
            manifest = read_json(manifest_path(p4_comparison, split, init))
            if manifest['split'] != split or manifest['initialization'] != init:
                raise ValueError('Development predictions refer to a different split or initialization')
            base = load_frozen(Path(manifest['run_records']['HDN-DDI']['scores']), test)
            predictions = probabilities(base, votes, usable, weights)
            per_init[init] = dict(full=evaluate(frame, test.Y.to_numpy(), predictions, usable, 0, 8410+split),
                                  without_calibration_pairs=evaluate(frame, test.Y.to_numpy(), predictions, usable,
                                                                      0, 8410+split, restrict=good))
        records[split] = dict(rows_with_calibration_pairs=int((~good).sum()), initializations=per_init)
        print(f'Diagnostic split {split}: evaluated both archived initializations', flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'bio2rdf', 'p4_comparison', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--stage', choices=('calibrate', 'evaluate'), required=True)
    args = parser.parse_args()

    protocol_path = args.out/'protocol.json'
    locked = read_json(protocol_path)
    _, development, cohorts, metadata = load_cohorts(args.original)
    if locked['split'] != metadata or locked['retrieval']['k'] != K or locked['initialization'] != 0:
        raise ValueError('Confirmation protocol does not match the current inputs')
    model_path = args.out/'init-0/best.pt'
    training = read_json(args.out/'init-0/training.json')
    hashes = dict(protocol_sha256=digest(protocol_path), model_sha256=digest(model_path),
                  evaluator_sha256=digest(Path(__file__)),
                  retrieval_sha256=digest(Path(__file__).with_name('audit_p83_label_transfer.py')),
                  calibration_row_sha256=metadata['row_index_sha256']['cold_validation'])
    calibration_path = args.out/'calibration.json'
    if calibration_path.is_file():
        calibration = read_json(calibration_path)
        if any(calibration[k] != v for k, v in hashes.items()):
            raise ValueError('Locked calibration differs from the current checkpoint or protocol')
        if args.stage == 'calibrate':
            return
        completed = args.out/'comparison.json'
        if completed.is_file():
            published = read_json(completed)
            if any(published[k] != v for k, v in hashes.items()) or published['calibration_sha256'] != digest(calibration_path):
                raise ValueError('Confirmation report differs from the locked calibration or inputs')
            return
    elif args.stage == 'evaluate':
        raise ValueError('Fit and lock weights on cold validation before opening confirmation')

    channels, source, excluded = bio2rdf(args.bio2rdf)
    if locked['mechanism_files'] != source['files']:
        raise ValueError('Bio2RDF inputs differ from the locked P8.1 audit')
    profiles = {role: channels[f'bio2rdf_{role}']['profiles'] for role in ('target', 'enzyme')}
    train, cold_validation = cohorts['train'], cohorts['cold_validation']
    model_args, batch = locked['baseline']['model_args'], locked['baseline']['evaluation_batch_size']
    selected = cold_validation if args.stage == 'calibrate' else cohorts['test']
    training_and_selected = drug_ids(train) | drug_ids(selected)
    if args.stage == 'evaluate':
        training_and_selected |= set().union(*(drug_ids(s[0]) | drug_ids(s[2]) for s, _ in development))
    fingerprints, sizes = chemistry(training_and_selected)
    frame, votes, usable = retrieval(train, selected, fingerprints, sizes, profiles)
    base = infer(model_path, model_args, selected, batch)
    labels = selected.Y.to_numpy()

    if args.stage == 'calibrate':
        grid = locked['fusion']['grid']
        g3 = frame.group.eq('G3').to_numpy()
        weights = fit_weights(base, votes, usable, labels, g3, grid)
        write_json(calibration_path, dict(**hashes, records=len(frame), g3_rows=int(g3.sum()),
                                          g3_drugs=int(frame.loc[g3, 'drug'].nunique()), weights=weights))
        print('Locked validation lambdas', {arm: item['weight'] for arm, item in weights.items()}, flush=True)
        return

    weights = calibration['weights']
    p = probabilities(base, votes, usable, weights)
    summary = evaluate(frame, labels, p, usable, locked['evaluation']['replicates'], 8419)
    pairs = {tuple(key) for key in pair_keys(selected).unique()}
    leakage_inventory = {name: len(pairs & source_pairs) for name, source_pairs in excluded.items()}
    np.savez_compressed(args.out/'confirmation-scores.npz', row=selected.index.to_numpy(), y=labels,
                        drug=frame.drug.to_numpy(dtype=str), group=frame.group.to_numpy(dtype=str),
                        target_available=usable['B_target'], **p)
    print('Confirmation evaluated with locked validation weights', flush=True)
    development_summary = diagnostics(development, cold_validation, args.p4_comparison, fingerprints, sizes,
                                      profiles, weights)
    report = dict(**hashes, calibration_sha256=digest(calibration_path), calibration=calibration,
                  initialization=locked['initialization'], baseline_best_epoch=training['best']['epoch'],
                  baseline_epochs=len(training['history']),
                  baseline_training_seconds=sum(row['seconds'] for row in training['history']),
                  excluded_source_pair_overlap=leakage_inventory,
                  confirmation=summary, development_diagnostics=development_summary)
    write_json(args.out/'comparison.json', report)


if __name__ == '__main__':
    main()

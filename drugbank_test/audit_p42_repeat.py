"""Reproduce P4 by initialization and compare chemical-distance slopes on paired drug rows."""
import argparse
from itertools import combinations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from audit_cross_model_chemical import (MATCHED_BUDGET_KEYS, assess, drug_ids, group_test_drugs, load_frozen)
from audit_p4_scaffold_robustness import (CHEM_CONTROLS, DENSITY, EVENT_ROLE, molecule_descriptors,
                                         scaffold_features, structure_models)
from p14_regression import estimate
from train_ddi86 import SA_DDI, audit_split, write_json


MODELS = ('HDN-DDI', 'SA-DDI', 'STNN-DDI-M')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def annotate_frame(frame, drugs, train, test):
    np.testing.assert_array_equal(frame.row, test.index)
    known = drug_ids(train)
    cold_head, cold_tail = ~test.ID1.isin(known), ~test.ID2.isin(known)
    if not (cold_head ^ cold_tail).all():
        raise ValueError('Expected one training drug and one held-out drug per test row')
    np.testing.assert_array_equal(frame.drug, np.where(cold_head, test.ID1, test.ID2))
    np.testing.assert_array_equal(frame.partner, np.where(cold_head, test.ID2, test.ID1))
    np.testing.assert_array_equal(frame.cold_role, np.where(cold_head, 'head', 'tail'))
    np.testing.assert_array_equal(frame.group, np.select(
        [frame.chemical_similarity.ge(.60), frame.chemical_similarity.ge(.40)],
        ['G1', 'G2'], default='G3'))
    np.testing.assert_allclose(frame.chemical_distance, 1 - frame.chemical_similarity, atol=1e-12)
    if not set(frame.nearest_training_drug) <= known:
        raise ValueError('Nearest neighbours must be training drugs')

    common = [col for col in frame if col in drugs and col != 'drug']
    mapped = drugs.set_index('drug').loc[frame.drug, common].reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[common], mapped, rtol=1e-12, atol=1e-12)
    new_cols = ['drug', *[col for col in drugs if col not in frame]]
    frame = frame.merge(drugs[new_cols], on='drug', validate='many_to_one')
    np.testing.assert_array_equal(frame.row, test.index)
    frame['event'] = test.Y.to_numpy()
    frame['train_event_support'] = np.bincount(train.Y, minlength=86)[frame.event]
    return frame


def evaluation_frame(train, test, aligned, robustness):
    frame = pd.read_csv(aligned/'comparison/test-pair-groups-0.csv')
    drugs = pd.read_csv(robustness/'single-drug-structure.csv', keep_default_na=False)
    archived = pd.read_csv(aligned/'comparison/drug-groups-0.csv')
    pd.testing.assert_frame_equal(archived, drugs[archived.columns], rtol=1e-12, atol=1e-12)
    return annotate_frame(frame, drugs, train, test)


def chemical_frame(train, test):
    """Build controls exclusively from molecular structures and the current training inventory."""
    fingerprints, sizes, _, descriptors = molecule_descriptors(drug_ids(train) | drug_ids(test))
    frame, groups = group_test_drugs(train, test, fingerprints, sizes)
    drugs = scaffold_features(groups, drug_ids(train), fingerprints, descriptors)
    return annotate_frame(frame, drugs, train, test), drugs


def predictions_for_init(args, test, split, config):
    predictions, runs = {}, {}
    for model in MODELS:
        if args.split == 0 and args.init == 0 and model == 'HDN-DDI':
            scores = args.hdn_scores/'split-0/init-0/B/scores.npz'
            run = args.original/'seed-0'
            epochs = len((run/'history.jsonl').read_text().splitlines())
            metrics = read_json(run/'metrics.json')
            checkpoint = metrics['best_epoch']
        else:
            root = (args.aligned if args.split == 0 and args.init == 0
                    else args.repeat/f'split-{args.split}/init-{args.init}')
            run = root/model/f'seed-{args.split}'
            protocol = read_json(run/'protocol.json')
            if protocol['initialization'] != args.init or protocol.get('split_seed', 0) != args.split:
                raise ValueError(f'Unexpected split or training initialization at {run}')
            if any(protocol[key] != config[key] for key in MATCHED_BUDGET_KEYS) or protocol['decay'] != .96:
                raise ValueError(f'Unexpected training budget at {run}')
            scores = run/'scores.npz'
            metrics = read_json(run/'metrics.json')
            epochs, checkpoint = len(metrics['history']), metrics['best']['epoch']
        if read_json(run/'split.json') != split:
            raise ValueError(f'Split hashes differ at {run}')
        if not (1 <= checkpoint <= epochs <= config['epochs']):
            raise ValueError(f'Invalid checkpoint or training length at {run}')
        if epochs < config['epochs'] and epochs - checkpoint != config['patience']:
            raise ValueError(f'Expected completion by the budget or early stopping at {run}')
        predictions[model] = load_frozen(scores, test)
        runs[model] = dict(scores=str(scores.resolve()), epochs=epochs, best_epoch=checkpoint,
                           metrics=metrics['test'])
    return predictions, runs


def interactions(frame, predictions, adjusted, draws):
    """Differences of slopes with identical rows, design and bootstrap cluster weights."""
    labels = frame.event.to_numpy()
    outcomes = {name: ((p.argmax(1) == labels).astype(float),
                       p[np.arange(len(labels)), labels].astype(float))
                for name, p in predictions.items()}
    results = {}
    for first, second in combinations(predictions, 2):
        first_correct, first_probability = outcomes[first]
        second_correct, second_probability = outcomes[second]
        difference = frame.assign(correct=first_correct-second_correct,
                                  true_probability=first_probability-second_probability)
        result = estimate(difference, 'chemical_distance', EVENT_ROLE, False,
                          np.random.default_rng(46318), draws,
                          adjusters=[*CHEM_CONTROLS, *DENSITY, 'scaffold_novel'], exposure_step=.10)
        for outcome, entry in result['effects'].items():
            first_slope = adjusted[first]['full']['effects'][outcome]['estimate_pp']
            second_slope = adjusted[second]['full']['effects'][outcome]['estimate_pp']
            np.testing.assert_allclose(entry['estimate_pp'], first_slope-second_slope, atol=1e-9)
        results[f'{first} minus {second}'] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'hdn_scores', 'aligned', 'robustness', 'repeat'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--split', type=int, choices=(0, 1), default=0)
    parser.add_argument('--init', type=int, required=True)
    parser.add_argument('--replicates', type=int, default=1000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error('--replicates must be positive')
    sys.path.insert(0, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    rows, _, _ = load_drug_type_data(SA_DDI/'data/drugbank.tab',
                                     SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    splits, source = split_single_cold_drug_types(rows, args.split)
    split = read_json(args.original/f'seed-{args.split}/split.json')
    if audit_split(splits, source) != split:
        raise ValueError(f'Split {args.split} does not match the archived split')
    config = read_json(args.original/'config.json')
    train, _, test = splits
    destination = args.repeat/'comparison'
    if args.split == 0:
        frame = evaluation_frame(train, test, args.aligned, args.robustness)
    else:
        destination = destination/f'split-{args.split}'
        frame, drugs = chemical_frame(train, test)
        reference = pd.read_csv(args.aligned.parent/'diagnostic'/f'drug-groups-{args.split}.csv')
        pd.testing.assert_frame_equal(drugs[reference.columns], reference, rtol=1e-12, atol=1e-12)
    predictions, runs = predictions_for_init(args, test, split, config)
    assessments, adjusted = {}, {}
    for name, probs in predictions.items():
        assessments[name] = assess(frame, probs, args.split, args.replicates)
        np.testing.assert_allclose(assessments[name]['full_macro_f1'], runs[name]['metrics']['F1'], atol=1e-5)
        adjusted[name] = structure_models(frame, probs, args.replicates)
    result = dict(
        split=args.split, initialization=args.init, rows=len(frame), drugs=int(frame.drug.nunique()),
        row_hashes=split['row_index_sha256'], similarity_thresholds={'G1_min': .60, 'G2_min': .40},
        bootstrap_drug_draws=args.replicates, training={key: config[key] for key in MATCHED_BUDGET_KEYS},
        run_records=runs, grouped_metrics=assessments, scaffold_adjusted=adjusted,
        interaction_definition='First minus second adjusted slope, in pp per +0.10 distance; '
                               'paired by test row, with pointwise 95% drug-cluster intervals',
        model_interactions=interactions(frame, predictions, adjusted, args.replicates))
    destination.mkdir(parents=True, exist_ok=True)
    if args.split != 0:
        drugs.to_csv(destination/'single-drug-structure.csv', index=False)
    path = destination/f'init-{args.init}.json'
    write_json(path, result)
    print(f'Wrote {path} for {len(frame)} aligned single-cold rows', flush=True)


if __name__ == '__main__':
    main()

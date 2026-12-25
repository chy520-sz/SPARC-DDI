"""Freeze a fresh single-cold confirmation split and train its HDN-DDI baseline."""
import argparse
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_cross_model_chemical import MATCHED_BUDGET_KEYS, drug_ids
from audit_p42_repeat import read_json
from long_granularity import fit
from train_ddi86 import GRAPH_CACHE, SA_DDI, CollateDrugPairs, HDN_DDI, audit_split, load_graphs, write_json
from train_p5_training_coverage import coverage_metrics


SPLIT_SEED = 8401
CONFIRMATION_DRUGS = 196
COLD_VALIDATION_DRUGS = 196
INITIALIZATION = 0
LAMBDA_GRID = [i / 20 for i in range(21)]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pair_keys(rows):
    a, b = rows.ID1.to_numpy(), rows.ID2.to_numpy()
    return pd.MultiIndex.from_arrays([np.where(a < b, a, b), np.where(a < b, b, a)])


def make_confirmation(rows, development, rng):
    """Allocate drugs and warm validation pairs using only the frozen IDs and topology."""
    dev_drugs = set().union(*(d['held_out_drug_ids'] for _, d in development))
    eligible = sorted(drug_ids(rows) - dev_drugs)
    order = rng.permutation(eligible)
    confirmation = set(order[:CONFIRMATION_DRUGS].tolist())
    cold_validation = set(order[CONFIRMATION_DRUGS:CONFIRMATION_DRUGS+COLD_VALIDATION_DRUGS].tolist())
    if len(confirmation) != CONFIRMATION_DRUGS or len(cold_validation) != COLD_VALIDATION_DRUGS:
        raise ValueError('Insufficient distinct drugs for the independently held-out groups')
    heldout = confirmation | cold_validation
    warm = rows.loc[~rows.ID1.isin(heldout) & ~rows.ID2.isin(heldout)]
    warm_keys = pair_keys(warm)
    unique = warm_keys.unique().sort_values()
    validation_keys = unique.take(rng.permutation(len(unique))[:len(unique)//4])
    use_for_validation = warm_keys.isin(validation_keys)
    # A warm drug with all incident pairs in validation remains a legitimate training reference.
    uncovered = drug_ids(warm) - drug_ids(warm.loc[~use_for_validation])
    if uncovered:
        restoring = warm_keys[warm.ID1.isin(uncovered) | warm.ID2.isin(uncovered)].unique()
        use_for_validation &= ~warm_keys.isin(restoring)
    train, warm_validation = warm.loc[~use_for_validation], warm.loc[use_for_validation]
    known = drug_ids(train)
    if known != drug_ids(warm) or known & heldout:
        raise ValueError('Warm validation requires coverage of all warm drugs and no held-out drugs')

    def single_cold(drugs):
        head, tail = rows.ID1.isin(drugs), rows.ID2.isin(drugs)
        return rows.loc[(head & rows.ID2.isin(known)) | (tail & rows.ID1.isin(known))]

    cold = single_cold(cold_validation)
    test_candidates = single_cold(confirmation)
    old_pairs = pair_keys(pd.concat([s[2] for s, _ in development], ignore_index=True)).unique()
    independent = ~pair_keys(test_candidates).isin(old_pairs)
    test = test_candidates.loc[independent]
    if pair_keys(test).isin(old_pairs).any() or (confirmation | cold_validation) & dev_drugs:
        raise ValueError('A development test pair or drug entered the confirmation plan')
    cohorts = {'train': train, 'warm_validation': warm_validation, 'cold_validation': cold, 'test': test}
    if any(not len(s) for s in cohorts.values()) or len(set().union(*(set(s.index) for s in cohorts.values()))) != sum(map(len, cohorts.values())):
        raise ValueError('The confirmation cohorts must be non-empty and pairwise row-disjoint')
    metadata = dict(split_seed=SPLIT_SEED, excluded_development_drugs=len(dev_drugs),
                    confirmation_drugs=sorted(confirmation), cold_validation_drugs=sorted(cold_validation),
                    dropped_previous_test_pair_rows=int((~independent).sum()),
                    rows={name: len(s) for name, s in cohorts.items()},
                    row_index_sha256={name: hashlib.sha256(s.index.to_numpy(dtype='<i8').tobytes()).hexdigest()
                                      for name, s in cohorts.items()})
    return cohorts, metadata


def load_cohorts(original):
    sys.path.insert(1, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    rows, _, _ = load_drug_type_data(SA_DDI/'data/drugbank.tab',
                                     SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    development = [split_single_cold_drug_types(rows, s) for s in (0, 1)]
    for s, (splits, source) in enumerate(development):
        if audit_split(splits, source) != read_json(original/f'seed-{s}/split.json'):
            raise ValueError(f'Development split {s} differs from the archived protocol')
    cohorts, metadata = make_confirmation(rows, development, np.random.default_rng(SPLIT_SEED))
    return rows, development, cohorts, metadata


def protocol(coverage, cfg, model_args, metadata):
    return dict(split=metadata, initialization=INITIALIZATION,
                baseline={**{k: cfg[k] for k in MATCHED_BUDGET_KEYS}, 'lr_decay': .96, 'model_args': model_args},
                source_coverage_sha256=digest(coverage),
                mechanism_files=read_json(coverage)['sources']['bio2rdf']['files'],
                retrieval=dict(k=5, scoring='P8.3 same known partner and role, positive similarity, score weights with boundary ties',
                               references='training records only',
                               random='P8.3 exact target degree matched expected vote with matching score mass'),
                arms=dict(A='frozen HDN-DDI', B='target retrieval with P8.3 chemical fallback',
                          C='HDN-DDI plus chemistry', D='HDN-DDI plus degree matched random target',
                          E='HDN-DDI plus true targets', F='HDN-DDI plus enzymes'),
                fusion=dict(grid=LAMBDA_GRID, parameters_per_arm=1, score='G3 observed-event Macro-F1',
                            fitting='cold validation only, one scalar per fused arm; choose smallest lambda at ties',
                            fallback='Use frozen HDN-DDI when the corresponding retrieval has no usable neighbor'),
                evaluation=dict(thresholds=[.40, .60], group_macro='observed-event Macro-F1 and Macro-AP',
                                overall_macro='all 86 events', replicates=1000, cluster='unseen drug',
                                primary='all G3 test rows; E minus A, B, C, D',
                                diagnostic='Locked validation parameters applied to four archived HDN development runs',
                                selection='No use of confirmation outcomes, including for checkpoint or method choice'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'coverage', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    _, _, cohorts, metadata = load_cohorts(args.original)
    cfg = read_json(args.original/'config.json')
    model_args = torch.load(args.original/'seed-0/best.pt', map_location='cpu', weights_only=True)['model_args']
    frozen = protocol(args.coverage, cfg, model_args, metadata)
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out/'protocol.json'
    if destination.is_file():
        if read_json(destination) != frozen:
            raise ValueError('Existing confirmation protocol differs from the reconstructed protocol')
    else:
        write_json(destination, frozen)
    print(f'Locked cohort rows: {metadata["rows"]}', flush=True)

    out = args.out/'init-0'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'training.json').is_file() and (out/'best.pt').is_file():
        return
    train, validation = cohorts['train'], cohorts['warm_validation']
    collate = CollateDrugPairs(*load_graphs(GRAPH_CACHE, drug_ids(train)))
    random.seed(INITIALIZATION)
    np.random.seed(INITIALIZATION)
    torch.manual_seed(INITIALIZATION)
    model = HDN_DDI(**model_args).cuda()
    history = fit(model, (train, validation, None), collate, INITIALIZATION, out, cfg, coverage_metrics)
    write_json(out/'training.json', history)


if __name__ == '__main__':
    main()

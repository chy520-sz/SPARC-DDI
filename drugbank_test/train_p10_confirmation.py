"""Reserve a new single-cold cohort and train a matching HDN-DDI checkpoint."""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_cross_model_chemical import drug_ids
from audit_p42_repeat import read_json
from long_granularity import fit
from p9_frozen_logits import ARCHIVE, DEVELOPMENT_ARCHIVE, HISTORICAL, SEED
from train_ddi86 import GRAPH_CACHE, SA_DDI, CollateDrugPairs, HDN_DDI, load_graphs, write_json
from train_p5_training_coverage import coverage_metrics
from train_p84_confirmation import digest, load_cohorts, pair_keys


P10 = ARCHIVE / 'p10-relation-transfer/seed-0'
RESERVE_DRUGS = 196


def row_hash(rows):
    return hashlib.sha256(rows.index.to_numpy(dtype='<i8').tobytes()).hexdigest()


def reserve_cohorts():
    rows, development, previous, historical = load_cohorts(DEVELOPMENT_ARCHIVE)
    protocol = read_json(HISTORICAL/'protocol.json')
    if historical != protocol['split']:
        raise ValueError('Historical P8.4 cohort differs from its locked protocol')
    already_cold = set().union(*(d['held_out_drug_ids'] for _, d in development),
                               historical['confirmation_drugs'], historical['cold_validation_drugs'])
    warm_ids = drug_ids(previous['train'])
    candidates = sorted(warm_ids - already_cold)
    order = np.random.default_rng(SEED).permutation(candidates)
    reserve = set(order[:RESERVE_DRUGS])
    if len(reserve) != RESERVE_DRUGS:
        raise ValueError('Insufficient new cold drugs')

    def warm_only(part):
        return part.loc[~part.ID1.isin(reserve) & ~part.ID2.isin(reserve)]

    train, warm = (warm_only(previous[key]) for key in ('train', 'warm_validation'))
    # Preserve the warm checkpoint selection condition after removing reserved drugs.
    orphan = drug_ids(warm) - drug_ids(train)
    restoring = pair_keys(warm.loc[warm.ID1.isin(orphan) | warm.ID2.isin(orphan)]).unique()
    moved = pair_keys(warm).isin(restoring)
    train, warm = pd.concat([train, warm.loc[moved]]).sort_index(), warm.loc[~moved]
    known = drug_ids(train)
    cold_validation = previous['cold_validation']
    cold_validation = cold_validation.loc[cold_validation.ID1.isin(known) ^ cold_validation.ID2.isin(known)]
    eligible = (rows.ID1.isin(reserve) & rows.ID2.isin(known)) | (rows.ID2.isin(reserve) & rows.ID1.isin(known))
    test_candidates = rows.loc[eligible]
    historical_pairs = pair_keys(pd.concat([*(parts[2] for parts, _ in development),
                                           previous['cold_validation'], previous['test']])).unique()
    used = pair_keys(test_candidates).isin(historical_pairs)
    test = test_candidates.loc[~used]
    cohorts = dict(train=train, warm_validation=warm, cold_validation=cold_validation, test=test)
    if (not all(map(len, cohorts.values())) or reserve & (drug_ids(train) | drug_ids(warm) | drug_ids(cold_validation))
            or not drug_ids(warm) <= known or pair_keys(train).isin(pair_keys(warm)).any()
            or not (test.ID1.isin(known) ^ test.ID2.isin(known)).all()
            or not (cold_validation.ID1.isin(known) ^ cold_validation.ID2.isin(known)).all()
            or (drug_ids(test) - known) & already_cold
            or pair_keys(test).isin(historical_pairs).any()):
        raise ValueError('New partition failed the single-cold and pair-overlap checks')
    manifest = dict(seed=SEED, baseline=protocol['baseline'], mechanism_files=protocol['mechanism_files'],
                    historical_protocol_sha256=digest(HISTORICAL/'protocol.json'),
                    split_script_sha256=digest(Path(__file__)), source_data_sha256=digest(SA_DDI/'data/drugbank.tab'),
                    reserve_drugs=sorted(reserve), actual_test_cold_drugs=sorted(drug_ids(test)-known),
                    previous_test_or_validation_pairs_removed=int(used.sum()),
                    warm_rows_restored=int(moved.sum()), rows={name: len(part) for name, part in cohorts.items()},
                    row_hashes={name: row_hash(part) for name, part in cohorts.items()},
                    rule='Exclude historical cold drugs from the reserve candidate list, retain P8.4 warm split '
                         'outside the reserve, and remove historically evaluated cold pairs from new test.')
    return cohorts, manifest


def locked_partition(out):
    cohorts, manifest = reserve_cohorts()
    out.mkdir(parents=True, exist_ok=True)
    path = out/'split-lock.json'
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError('Prospective split or input no longer matches its lock')
    else:
        write_json(path, manifest)
    return cohorts, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=P10)
    parser.add_argument('--lock-only', action='store_true')
    args = parser.parse_args()
    cohorts, manifest = locked_partition(args.out)
    print('Locked prospective cohorts', manifest['rows'], flush=True)
    if args.lock_only:
        return
    out = args.out/'hdn'
    out.mkdir(exist_ok=True)
    if (out/'training.json').is_file() and (out/'best.pt').is_file():
        return
    train, valid = cohorts['train'], cohorts['warm_validation']
    cfg = manifest['baseline']
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = HDN_DDI(**cfg['model_args']).cuda()
    collate = CollateDrugPairs(*load_graphs(GRAPH_CACHE, drug_ids(train)))
    training = fit(model, (train, valid, None), collate, SEED, out, cfg, coverage_metrics)
    write_json(out/'training.json', training)


if __name__ == '__main__':
    main()

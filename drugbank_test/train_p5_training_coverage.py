"""Train unchanged HDN-DDI on matched near- and far-donor subsets of the same training split."""
import argparse
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score, f1_score, precision_score, roc_auc_score

from audit_cross_model_chemical import (MATCHED_BUDGET_KEYS, assess, drug_ids, group_test_drugs, load_frozen)
from audit_p42_repeat import chemical_frame, interactions, read_json
from audit_p4_scaffold_robustness import molecule_descriptors, performance, structure_models
from long_granularity import fit, save_checkpoint
from p14_aligned_metrics import paired_group_changes
from train_ddi86 import (GRAPH_CACHE, SA_DDI, CollateDrugPairs, HDN_DDI, audit_split,
                         load_graphs, make_loader, run_batches, write_json)
from train_p4_aligned_sa import prepare_run


def coverage_metrics(probabilities, labels):
    """Keep the 86-class macro averages and expose the defined classwise AUCs."""
    classes = np.arange(probabilities.shape[1])
    observed = np.unique(labels)
    predictions = probabilities.argmax(axis=1)
    truth = labels[:, None] == observed
    scores = probabilities[:, observed]
    auc = float(np.mean([roc_auc_score(y, p) for y, p in zip(truth.T, scores.T)])) if len(observed) > 1 else None
    return dict(F1=f1_score(labels, predictions, labels=classes, average='macro', zero_division=0),
                AUC=auc if len(observed) == len(classes) else None, observed_AUC=auc,
                AUPR=average_precision_score(truth, scores, average='macro') * len(observed) / len(classes),
                Accuracy=float(np.mean(predictions == labels)),
                Precision=precision_score(labels, predictions, labels=classes, average='macro', zero_division=0),
                ranking_events=len(observed))


def subset_with_drugs(rows, ids):
    return rows.loc[rows.ID1.isin(ids) & rows.ID2.isin(ids)]


def rows_by_donor(train, donors, core):
    buckets = {drug: {} for drug in sorted(donors)}
    for row in subset_with_drugs(train, donors | core).itertuples():
        if row.ID1 in donors and row.ID2 in core:
            buckets[row.ID1].setdefault((row.ID2, 'head', int(row.Y)), int(row.Index))
        elif row.ID2 in donors and row.ID1 in core:
            buckets[row.ID2].setdefault((row.ID1, 'tail', int(row.Y)), int(row.Index))
    return buckets


def pair_donors(train, near, far, core):
    near_rows = rows_by_donor(train, set(near), core)
    far_rows = rows_by_donor(train, set(far), core)
    keys = sorted({key for columns in (near_rows, far_rows) for rows in columns.values() for key in rows})
    key_index = {key: i for i, key in enumerate(keys)}

    def incidence(pools):
        i, j = zip(*((i, key_index[key]) for i, rows in enumerate(pools.values()) for key in rows))
        return csr_matrix((np.ones(len(i), dtype=np.int32), (i, j)), shape=(len(pools), len(keys)))

    shares = (incidence(near_rows) @ incidence(far_rows).T).toarray()
    # Incidence follows the dict insertion order, so use its indices for the assigned donors.
    near_order, far_order = list(near_rows), list(far_rows)
    a, b = linear_sum_assignment(shares, maximize=True)
    matches, rows_a, rows_b = [], [], []
    for i, j in zip(a, b):
        if not shares[i, j]:
            continue
        x, y = near_order[i], far_order[j]
        common = sorted(near_rows[x].keys() & far_rows[y].keys())
        rows_a.extend(near_rows[x][k] for k in common)
        rows_b.extend(far_rows[y][k] for k in common)
        matches.append(dict(near=x, far=y, rows=len(common)))
    if not matches:
        raise ValueError('No training donors shared an event, partner and direction')
    return matches, rows_a, rows_b


def occurrence_counts(rows):
    return pd.concat([rows.ID1, rows.ID2]).value_counts()


def design_subsets(train, validation, test):
    known = sorted(drug_ids(train))
    fingerprints, sizes, _, _ = molecule_descriptors(set(known) | drug_ids(test))
    test_rows, test_drugs = group_test_drugs(train, test, fingerprints, sizes)
    targets = sorted(test_drugs.loc[test_drugs.group.eq('G3'), 'drug'])
    refs = [fingerprints[drug] for drug in known]
    similarity = np.array([DataStructs.BulkTanimotoSimilarity(fingerprints[drug], refs) for drug in targets])
    # Rank by proximity relative to each target's original nearest training neighbour.
    rank_score = (similarity / similarity.max(axis=1, keepdims=True)).max(axis=0)
    rank = np.argsort(-rank_score, kind='stable')
    quarter = len(known) // 4
    near = [known[i] for i in rank[:quarter]]
    far = [known[i] for i in rank[-quarter:]]
    core_rows = subset_with_drugs(train, set(known) - set(near) - set(far))
    core = drug_ids(core_rows)
    matches, near_ids, far_ids = pair_donors(train, near, far, core)
    near_train = pd.concat([core_rows, train.loc[near_ids]])
    far_train = pd.concat([core_rows, train.loc[far_ids]])
    assert near_train.index.is_unique and far_train.index.is_unique
    assert drug_ids(near_train) & drug_ids(far_train) == core
    np.testing.assert_array_equal(near_train.Y, far_train.Y)
    near_counts, far_counts = occurrence_counts(near_train), occurrence_counts(far_train)
    np.testing.assert_array_equal(near_counts.loc[sorted(core)], far_counts.loc[sorted(core)])
    np.testing.assert_array_equal(near_counts.loc[[x['near'] for x in matches]],
                                  far_counts.loc[[x['far'] for x in matches]])

    # Keep the original seen partner trained in both arms and preserve the original cold endpoint.
    test_ids = test_rows.loc[test_rows.partner.isin(core), 'row'].tolist()
    validation_ids = subset_with_drugs(validation, core).index.tolist()
    if not test_ids or not validation_ids:
        raise ValueError('No common evaluation rows after restricting to shared core drugs')
    retained = test_rows.loc[test_rows.row.isin(test_ids)].drop_duplicates('drug')
    near_mask = np.isin(known, list(drug_ids(near_train)))
    far_mask = np.isin(known, list(drug_ids(far_train)))
    coverage = pd.DataFrame(dict(drug=targets, original_similarity=similarity.max(axis=1),
                                 near_similarity=similarity[:, near_mask].max(axis=1),
                                 far_similarity=similarity[:, far_mask].max(axis=1),
                                 retained=np.isin(targets, retained.drug)))
    coverage['near_minus_far'] = coverage.near_similarity - coverage.far_similarity
    return dict(core_rows=core_rows.index.tolist(), donor_rows={'near': near_ids, 'far': far_ids},
                validation_rows=validation_ids, test_rows=test_ids, matches=matches,
                counts=dict(train_rows=len(near_train), core_drugs=len(core), donors=len(matches),
                            events=int(near_train.Y.nunique()), validation_rows=len(validation_ids),
                            test_rows=len(test_ids), test_drugs=int(len(retained)),
                            test_groups=retained.group.value_counts().to_dict()),
                coverage=coverage.to_dict(orient='records'),
                selection='Donor quartiles ranked by nearest relative similarity to structural G3 targets. '
                          'The intervention uses held-out molecular structures; no held-out DDI labels select rows. '
                          'Exact matched donor rows share partner drug, event and donor role.')


def compare_budgets(frame, predictions, seed):
    """Use the same held-out drugs and event definitions at both checkpoint rules."""
    labels = frame.event.to_numpy(copy=True)
    groups = frame.groupby('group').indices
    results = {}
    for rule, arms in predictions.items():
        changes = paired_group_changes(frame, arms['near'], arms['far'], seed)
        overall = paired_group_changes(frame.assign(group='all'), arms['near'], arms['far'], seed)['all']
        # Classes absent from the entire test set contribute zero in the 86-class F1 and AP.
        scale = len(np.unique(labels)) / arms['near'].shape[1]
        for metric in ('macro_f1', 'macro_ap'):
            delta = overall[metric]
            delta['estimate'] *= scale
            delta['confidence_interval'] = [value * scale for value in delta['confidence_interval']]
        results[rule] = dict(
            arms={arm: {group: performance(labels[ids], prob[ids]) for group, ids in groups.items()}
                  for arm, prob in arms.items()},
            group_near_minus_far=changes,
            overall_86_near_minus_far=overall,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('stage', choices=('design', 'near', 'far', 'compare'))
    parser.add_argument('--split', type=int, default=1)
    parser.add_argument('--init', type=int, default=0)
    parser.add_argument('--design', type=Path, help='Reuse an existing matching manifest')
    parser.add_argument('--fixed-epoch', type=int, help='Also evaluate after this exact number of passes')
    parser.add_argument('--archive', type=Path, help='Resume the original runs into a separate output directory')
    args = parser.parse_args()
    sys.path.insert(0, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    config = read_json(args.original/'config.json')
    rows, _, _ = load_drug_type_data(SA_DDI/'data/drugbank.tab',
                                     SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    splits, source = split_single_cold_drug_types(rows, args.split)
    audit = audit_split(splits, source)
    original = args.original/f'seed-{args.split}'
    if audit != read_json(original/'split.json'):
        raise ValueError(f'Mismatched split {args.split}')
    train, validation, test = splits
    design_path = args.design or args.out/'design.json'
    if args.stage == 'design':
        design = dict(split=args.split, full_split_hashes=audit['row_index_sha256'],
                      **design_subsets(train, validation, test))
        args.out.mkdir(parents=True, exist_ok=True)
        if design_path.is_file() and design != read_json(design_path):
            raise ValueError('Existing design differs from reconstructed row allocation')
        write_json(design_path, design)
        print(design['counts'], flush=True)
        return

    design = read_json(design_path)
    if design['split'] != args.split or design['full_split_hashes'] != audit['row_index_sha256']:
        raise ValueError('Coverage design is from a different split')
    validation = validation.loc[design['validation_rows']]
    test = test.loc[design['test_rows']]
    if args.stage == 'compare':
        predictions, runs, supports = {}, {}, []
        fixed = {}
        design_hash = hashlib.sha256(design_path.read_bytes()).hexdigest()
        for arm in ('near', 'far'):
            out = args.out/arm
            protocol = read_json(out/'protocol.json')
            if (protocol['initialization'] != args.init or protocol['split_seed'] != args.split
                    or protocol['coverage_design_sha256'] != design_hash or protocol['arm'] != arm):
                raise ValueError(f'Incompatible coverage run at {out}')
            sampled = train.loc[design['core_rows'] + design['donor_rows'][arm]]
            if audit_split((sampled, validation, test), source) != read_json(out/'split.json'):
                raise ValueError(f'Coverage training rows differ at {out}')
            supports.append(np.bincount(sampled.Y, minlength=86))
            predictions[arm] = load_frozen(out/'scores.npz', test)
            result = read_json(out/'metrics.json')
            runs[arm] = dict(epochs=len(result['history']), best=result['best'], test=result['test'])
            if args.fixed_epoch is not None:
                if protocol.get('fixed_epoch') != args.fixed_epoch or result['fixed_epoch'] != args.fixed_epoch:
                    raise ValueError(f'Fixed epoch differs at {out}')
                batches = (len(sampled) + config['batch_size'] - 1) // config['batch_size']
                if result['fixed_steps'] != args.fixed_epoch * batches or len(result['history']) < args.fixed_epoch:
                    raise ValueError(f'Fixed optimizer step count differs at {out}')
                runs[arm].update(early_stop_epoch=result['early_stop_epoch'], fixed_steps=result['fixed_steps'],
                                 fixed_test=result['fixed_test'])
                fixed[arm] = load_frozen(out/'fixed-scores.npz', test)
        np.testing.assert_array_equal(*supports)
        frame, _ = chemical_frame(train, test)
        frame['train_event_support'] = supports[0][frame.event.to_numpy()]
        if args.fixed_epoch is not None:
            differences = np.array([record['near_minus_far'] for record in design['coverage'] if record['retained']])
            result = dict(split=args.split, initialization=args.init, fixed_epoch=args.fixed_epoch,
                          design_sha256=design_hash, counts=design['counts'],
                          coverage=dict(g3_drugs=len(differences), improved=int(np.count_nonzero(differences > 0)),
                                        mean=float(differences.mean()), median=float(np.median(differences))),
                          run_records=runs, comparison=compare_budgets(frame, {'fixed': fixed, 'early_stop': predictions}, args.init))
            write_json(args.out/'comparison.json', result)
            return
        adjusted = {name: structure_models(frame, prob, 1000) for name, prob in predictions.items()}
        result = dict(run_records=runs, models={name: assess(frame, prob, args.split, 1000)
                                               for name, prob in predictions.items()},
                      group_near_minus_far=paired_group_changes(frame, predictions['near'], predictions['far'], args.init),
                      scaffold_adjusted=adjusted, paired_slope_differences=interactions(frame, predictions, adjusted, 1000))
        write_json(args.out/'comparison.json', result)
        return

    arm = args.stage
    train = train.loc[design['core_rows'] + design['donor_rows'][arm]]
    arm_splits = (train, validation, test)
    donor_protocol = {key: config[key] for key in MATCHED_BUDGET_KEYS}
    donor_protocol.update(arm=arm, initialization=args.init, split_seed=args.split, decay=.96,
                          coverage_design_sha256=hashlib.sha256(design_path.read_bytes()).hexdigest())
    out = args.out/arm
    arm_audit = audit_split(arm_splits, source)
    if args.archive:
        if args.fixed_epoch is None:
            parser.error('--archive requires --fixed-epoch')
        archived = args.archive/arm
        if archived.resolve() == out.resolve():
            parser.error('--archive and out must differ')
        if donor_protocol != read_json(archived/'protocol.json') or arm_audit != read_json(archived/'split.json'):
            raise ValueError(f'Incompatible archive at {archived}')
        donor_protocol['archive'] = str(archived.resolve())
    if args.fixed_epoch is not None:
        donor_protocol['fixed_epoch'] = args.fixed_epoch
    complete = prepare_run(out, donor_protocol, arm_audit)
    if complete and (args.fixed_epoch is None or (out/'fixed-scores.npz').is_file()):
        return
    if args.archive and not (out/'last.pt').is_file():
        archived_state = torch.load(archived/'last.pt', map_location='cpu', weights_only=True)
        if archived_state['epoch'] >= args.fixed_epoch:
            if archived_state['epoch'] == args.fixed_epoch:
                fixed = archived_state['model']
            elif archived_state['best']['epoch'] == args.fixed_epoch:
                fixed = archived_state['best_model']
            else:
                raise ValueError(f'No archived checkpoint at epoch {args.fixed_epoch} in {archived}')
            save_checkpoint(out/'fixed.pt', fixed)
        save_checkpoint(out/'last.pt', archived_state)
    random.seed(args.init)
    np.random.seed(args.init)
    torch.manual_seed(args.init)
    model_args = torch.load(original/'best.pt', map_location='cpu', weights_only=True)['model_args']
    model = HDN_DDI(**model_args).cuda()
    ids = drug_ids(train) | drug_ids(validation) | drug_ids(test)
    collate = CollateDrugPairs(*load_graphs(GRAPH_CACHE, ids))
    history = fit(model, arm_splits, collate, args.init, out, config, coverage_metrics, fixed_epoch=args.fixed_epoch)
    loader = make_loader(test, collate, config['evaluation_batch_size'])
    loss, probabilities, labels = run_batches(model, loader, torch.nn.CrossEntropyLoss(), 'cuda')
    np.testing.assert_array_equal(labels, test.Y)
    np.savez_compressed(out/'scores.npz', row=test.index, y=labels, p=probabilities)
    metrics = dict(loss=loss, **coverage_metrics(probabilities, labels))
    if args.fixed_epoch is not None:
        if history['best']['epoch'] == args.fixed_epoch:
            fixed_prob, fixed_loss = probabilities, loss
        else:
            model.load_state_dict(torch.load(out/'fixed.pt', map_location='cpu', weights_only=True))
            fixed_loss, fixed_prob, fixed_labels = run_batches(model, loader, torch.nn.CrossEntropyLoss(), 'cuda')
            np.testing.assert_array_equal(fixed_labels, test.Y)
        np.savez_compressed(out/'fixed-scores.npz', row=test.index, y=labels, p=fixed_prob)
        history['fixed_test'] = dict(loss=fixed_loss, **coverage_metrics(fixed_prob, labels))
    # Older checkpoints encoded the undefined validation AUC as NaN.
    for record in [history['best'], *(entry['validation'] for entry in history['history'])]:
        if record['AUC'] is not None and not np.isfinite(record['AUC']):
            record['AUC'] = None
    write_json(out/'metrics.json', dict(test=metrics, **history))
    print(metrics, flush=True)


if __name__ == '__main__':
    main()

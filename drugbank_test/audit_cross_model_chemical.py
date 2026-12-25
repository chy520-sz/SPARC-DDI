"""Group frozen single-cold DDI predictions by training-only chemical similarity."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import f1_score

from audit_fragment_novelty_adjusted import point_summary
from p14_aligned_metrics import compare_groups
from p14_regression import estimate
from train_ddi86 import GRAPH_BLOB, GRAPH_CACHE, audit_split, write_json


ARCHIVES = Path(__file__).resolve().parents[1] / 'save' / 'ddi86'
MATCHED_BUDGET_KEYS = ('epochs','patience','batch_size','evaluation_batch_size','lr','weight_decay')


def drug_ids(rows):
    return set(rows.ID1) | set(rows.ID2)


def chemistry(drugs):
    payload = GRAPH_CACHE.read_bytes()
    digest = hashlib.sha1(f'blob {len(payload)}\0'.encode() + payload).hexdigest()
    if digest != GRAPH_BLOB:
        raise ValueError('The official HDN graph cache failed its checksum')
    cache = pickle.loads(payload)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fingerprints, sizes = {}, {}
    for drug in sorted(drugs):
        smiles, graph = cache[drug]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumHeavyAtoms():
            raise ValueError(f'Invalid cached SMILES for {drug}')
        fingerprints[drug] = generator.GetFingerprint(mol)
        explicit_fragments = int(graph.y.eq(1).sum()) if graph.y.eq(0).any() else 0
        sizes[drug] = (mol.GetNumHeavyAtoms(), explicit_fragments)
    return fingerprints, sizes


def group_test_drugs(train, test, fingerprints, sizes):
    known = sorted(drug_ids(train))
    known_fps = [fingerprints[drug] for drug in known]
    cold_head, cold_tail = ~test.ID1.isin(known), ~test.ID2.isin(known)
    if not (cold_head ^ cold_tail).all():
        raise ValueError('Expected exactly one unseen drug per test row')
    frame = pd.DataFrame(dict(
        row=test.index.to_numpy(),
        drug=np.where(cold_head,test.ID1,test.ID2),
        partner=np.where(cold_head,test.ID2,test.ID1),
        cold_role=np.where(cold_head,'head','tail')))
    records = []
    for drug in sorted(frame.drug.unique()):
        scores = DataStructs.BulkTanimotoSimilarity(fingerprints[drug],known_fps)
        best = int(np.argmax(scores))
        similarity = scores[best]
        atoms, fragments = sizes[drug]
        records.append(dict(drug=drug, nearest_training_drug=known[best],
                            chemical_similarity=similarity, chemical_distance=1-similarity,
                            group='G1' if similarity>=.60 else 'G2' if similarity>=.40 else 'G3',
                            heavy_atoms=atoms, fragment_types=fragments))
    groups = pd.DataFrame(records)
    frame = frame.merge(groups,on='drug',validate='many_to_one')
    np.testing.assert_array_equal(frame.row,test.index)
    groups['test_rows'] = groups.drug.map(frame.drug.value_counts())
    return frame,groups


def load_frozen(path, test):
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['row'],test.index.to_numpy())
        np.testing.assert_array_equal(saved['y'],test.Y.to_numpy())
        probabilities = saved['p']
    if probabilities.shape != (len(test),86) or not np.isfinite(probabilities).all():
        raise ValueError(f'Malformed prediction archive {path}')
    np.testing.assert_allclose(probabilities.sum(axis=1),1,atol=2e-6,rtol=0)
    return probabilities


def verify_archived(probabilities, test, expected_argmax, metric_path):
    preds = probabilities.argmax(1)
    np.testing.assert_array_equal(preds,expected_argmax)
    f1 = f1_score(test.Y,preds,labels=np.arange(86),average='macro',zero_division=0)
    expected = json.loads(metric_path.read_text())['test']['F1']
    np.testing.assert_allclose(f1,expected,atol=1e-5,rtol=0)
    return float(f1)


def load_aligned(root, seed, test, reference_split, hdn_config):
    path = root/f'seed-{seed}'
    protocol = json.loads((path/'protocol.json').read_text())
    split = json.loads((path/'split.json').read_text())
    if split != reference_split or protocol.get('initialization') != seed:
        raise ValueError(f'Aligned prediction cohort or seed differs at {path}')
    if any(protocol.get(key) != hdn_config[key] for key in MATCHED_BUDGET_KEYS) or protocol.get('decay') != .96:
        raise ValueError(f'Aligned prediction budget differs from HDN-DDI at {path}')
    probabilities = load_frozen(path/'scores.npz',test)
    archived = json.loads((path/'metrics.json').read_text())['test']
    score = f1_score(test.Y,probabilities.argmax(1),labels=np.arange(86),average='macro',zero_division=0)
    np.testing.assert_allclose(score,archived['F1'],atol=1e-5,rtol=0)
    return probabilities, protocol


def sa_probabilities(folder, test, graphs, device, batch_size):
    from dataset import DrugDataLoader, DrugTypeDataset
    from model import SA_DDI

    checkpoint = torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    if checkpoint['class_ids'] != list(range(1,87)):
        raise ValueError('Expected 86 SA-DDI labels in canonical order')
    model = SA_DDI(**checkpoint['model_args']).to(device).eval()
    model.load_state_dict(checkpoint['state_dict'])
    probability_batches, target_batches = [], []
    loader = DrugDataLoader(DrugTypeDataset(test,graphs),batch_size=batch_size,shuffle=False)
    with torch.inference_mode():
        for head, tail, labels in loader:
            scores = model.classify(head.to(device),tail.to(device))
            probability_batches.append(scores.softmax(1).cpu().numpy())
            target_batches.append(labels.numpy())
    np.testing.assert_array_equal(np.concatenate(target_batches),test.Y.to_numpy())
    return np.concatenate(probability_batches)


def assess(frame, probabilities, seed, replicates):
    labels = frame.event.to_numpy()
    frame = frame.assign(correct=probabilities.argmax(1)==labels,
                         true_probability=probabilities[np.arange(len(labels)),labels])
    groups = []
    for point in point_summary(frame,probabilities):
        groups.append(dict(group=point['group'],drugs=point['drugs'],pairs=point['pairs'],
                           events=point['events'],macro_f1=point['f1'],macro_ap=point['ap'],
                           error_rate=1-point['correct'],mean_true_probability=point['true_probability']))
    contrast = compare_groups(frame,probabilities,'G1','G3',seed,standardize_events=True,replicates=replicates)
    if contrast['metrics']:
        accuracy = contrast['metrics']['accuracy']
        errors = {}
        for side in ('left','right'):
            metric = accuracy[side]
            bounds = metric['confidence_interval']
            errors[side] = dict(estimate=1-metric['estimate'],
                                confidence_interval=[1-bounds[1],1-bounds[0]] if bounds is not None else None)
        # G3 error minus G1 error equals the original G1 accuracy minus G3 accuracy.
        errors['G3_minus_G1'] = accuracy['difference']
        contrast['metrics']['error_rate'] = errors
    slopes = estimate(frame,'chemical_distance',['event','cold_role'],False,
                      np.random.default_rng(73129+seed),replicates,exposure_step=.10)
    return dict(
        full_macro_f1=f1_score(labels,probabilities.argmax(1),labels=np.arange(86),average='macro',zero_division=0),
        groups=groups, common_event_contrast=contrast, event_role_adjusted_distance=slopes)


def run(args):
    if args.stnn_probabilities and not args.sa_probabilities:
        raise ValueError('Use aligned SA probabilities when including aligned STNN-DDI-M')
    # The archived run fixes the source dataset and preprocessed graph cache.
    config = json.loads((args.sa_run/'config.json').read_text())
    if config.get('split') != 'single-cold' or config.get('smoke_test'):
        raise ValueError('Expected the formal archived SA-DDI cold run')
    raw = Path(config['raw_data'])
    sys.path.insert(0,str(raw.parents[1]))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows,sa_graphs,_ = load_drug_type_data(raw,Path(config['graphs']))
    fingerprints,sizes = chemistry(drug_ids(rows))
    hdn_config = json.loads((args.hdn_original/'config.json').read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    metadata = dict(
        evaluation='budget_aligned_included_models' if args.sa_probabilities else 'archival_diagnostic',
        task='DrugBank directed single-drug cold 86-class classification',
        chemistry=dict(rdkit=rdBase.rdkitVersion,source='official HDN graph-cache SMILES',
                       fingerprint_radius=2,fingerprint_bits=2048,include_chirality=True,
                       reference='all unique drugs in each training split',
                       thresholds={'G1':'[0.60,1]','G2':'[0.40,0.60)','G3':'[0,0.40)'}),
        metrics=dict(groups='macro average over observed true classes in each chemical stratum',
                     contrast='shared events reweighted to the same pooled event proportions',
                     direction='G1 minus G3, except error-rate increase is G3 minus G1',
                     slope='per +0.10 chemical distance, adjusted for event by role, heavy atoms and cached fragment count'),
        training_protocols={
            'HDN-DDI': {k:hdn_config[k] for k in ('epochs','patience','batch_size','lr','weight_decay')},
            'SA-DDI_archive': {k:config[k] for k in ('epochs','batch_size','lr','weight_decay')}},
        sources=dict(hdn=str(args.hdn_scores.resolve()),sa=str(args.sa_run.resolve()),
                     aligned_sa_probabilities=str(args.sa_probabilities.resolve()) if args.sa_probabilities else None,
                     aligned_stnn_probabilities=str(args.stnn_probabilities.resolve()) if args.stnn_probabilities else None),
        bootstrap_replicates=args.replicates,
        splits={})
    for seed in args.seeds:
        splits,source = split_single_cold_drug_types(rows,seed)
        train,_,test = splits
        formal = args.hdn_original/f'seed-{seed}'
        stored_hdn = json.loads((formal/'split.json').read_text())
        assert audit_split(splits,source)==stored_hdn
        sa_folder = args.sa_run/f'seed-{seed}'
        stored_sa = json.loads((sa_folder/'split.json').read_text())
        assert stored_sa['held_out_drug_ids']==source['held_out_drug_ids']
        frame,groups = group_test_drugs(train,test,fingerprints,sizes)
        groups.to_csv(args.out/f'drug-groups-{seed}.csv',index=False)
        frame.to_csv(args.out/f'test-pair-groups-{seed}.csv',index=False)
        print(f'Split {seed} chemistry groups {groups.group.value_counts().to_dict()}',flush=True)
        frame['event'] = test.Y.to_numpy()
        frame['train_event_support'] = np.bincount(train.Y,minlength=86)[frame.event.to_numpy()]
        hdn_path = args.hdn_scores/f'split-{seed}'/f'init-{seed}'/'B'/'scores.npz'
        hdn = load_frozen(hdn_path,test)
        with np.load(ARCHIVES/'inter-attention'/f'predictions-{seed}.npz') as saved:
            np.testing.assert_array_equal(saved['row'],test.index)
            np.testing.assert_array_equal(saved['y'],test.Y)
            np.testing.assert_array_equal(saved['drug'],frame.drug)
            verify_archived(hdn,test,saved['original'],formal/'metrics.json')
        protocols = {}
        if args.sa_probabilities is not None:
            sa,protocols['SA-DDI'] = load_aligned(args.sa_probabilities,seed,test,stored_hdn,hdn_config)
        else:
            cache = args.out/f'sa-probabilities-{seed}.npz'
            if cache.is_file():
                sa = load_frozen(cache,test)
            else:
                sa = sa_probabilities(sa_folder,test,sa_graphs,device,args.inference_batch_size or config['batch_size'])
            with np.load(ARCHIVES/'sa-structure'/f'predictions-{seed}.npz') as saved:
                np.testing.assert_array_equal(saved['row'],test.index)
                verify_archived(sa,test,saved['SA'],sa_folder/'metrics.json')
            if not cache.is_file():
                np.savez_compressed(cache,row=test.index.to_numpy(),y=test.Y.to_numpy(),p=sa)
        predictions = {'HDN-DDI': hdn, 'SA-DDI': sa}
        if args.stnn_probabilities is not None:
            predictions['STNN-DDI-M'],protocols['STNN-DDI-M'] = load_aligned(
                args.stnn_probabilities,seed,test,stored_hdn,hdn_config)
        results={model:assess(frame,p,seed,args.replicates) for model,p in predictions.items()}
        write_json(args.out/f'metrics-{seed}.json', results)
        metadata['splits'][str(seed)] = dict(train_drugs=len(drug_ids(train)),test_drugs=len(groups),test_rows=len(test),
            groups={key:dict(drugs=len(part),rows=int(part.test_rows.sum()))
                    for key,part in groups.groupby('group')}, split_hash=stored_hdn.get('row_index_sha256'),
                    aligned_training_protocols=protocols)
        print(f'Split {seed} completed',flush=True)
    write_json(args.out/'protocol.json',metadata)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('hdn_original','hdn_scores','sa_run','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1])
    parser.add_argument('--sa-probabilities',type=Path)
    parser.add_argument('--stnn-probabilities',type=Path)
    parser.add_argument('--replicates',type=int,default=1000)
    parser.add_argument('--inference-batch-size',type=int)
    parser.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    run(parser.parse_args())

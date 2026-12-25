"""Seed-0 P4 robustness audit with separate frozen double-cold inference."""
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
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from audit_cross_model_chemical import drug_ids, group_test_drugs, load_aligned, load_frozen
from p14_regression import estimate
from train_ddi86 import GRAPH_BLOB, GRAPH_CACHE, SA_DDI, CollateDrugPairs, HDN_DDI, audit_split, load_graphs, make_loader, write_json
from train_p4_aligned_stnn import STNN_DDI_M


SEED = 0
EVENT_ROLE = ['event', 'cold_role']
CHEM_CONTROLS = ['mol_weight_scaled', 'on_bits_scaled', 'ring_aromatic', 'ring_nonaromatic', 'ring_mixed']
DENSITY = ['log_neighbours_040', 'log_neighbours_060']


def molecule_descriptors(ids):
    payload = GRAPH_CACHE.read_bytes()
    assert hashlib.sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest()==GRAPH_BLOB
    cache = pickle.loads(payload)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fingerprints, sizes, molecules, descriptors = {}, {}, {}, []
    for drug in sorted(ids):
        smiles, graph = cache[drug]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumHeavyAtoms():
            raise ValueError(f'Could not parse the official cached structure for {drug}')
        molecules[drug] = mol
        fp = generator.GetFingerprint(mol)
        fingerprints[drug] = fp
        sizes[drug] = (mol.GetNumHeavyAtoms(), int(graph.y.eq(1).sum()) if graph.y.eq(0).any() else 0)
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        typed = Chem.MolToSmiles(scaffold, isomericSmiles=False)
        generic = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if typed else ''
        rings = list(mol.GetRingInfo().AtomRings())
        aromatic = [all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring) for ring in rings]
        ring_type = ('acyclic' if not rings else 'aromatic' if all(aromatic)
                     else 'mixed' if any(aromatic) else 'nonaromatic')
        descriptors.append(dict(drug=drug, scaffold=typed, generic_scaffold=generic,
                                molecular_weight=Descriptors.MolWt(mol), ring_type=ring_type,
                                fingerprint_on_bits=fp.GetNumOnBits()))
    return fingerprints, sizes, molecules, pd.DataFrame(descriptors).set_index('drug')


def scaffold_features(groups, reference, fingerprints, descriptors):
    known = sorted(reference)
    refs = [fingerprints[d] for d in known]
    train = descriptors.loc[known]
    known_scaffolds = set(train.scaffold)-{''}
    known_generic = set(train.generic_scaffold)-{''}
    frame = groups.join(descriptors,on='drug',validate='one_to_one')
    for scaffold, inventory, field in [('scaffold', known_scaffolds, 'scaffold_status'),
                                       ('generic_scaffold', known_generic, 'generic_status')]:
        frame[field] = np.select([frame[scaffold].eq(''),frame[scaffold].isin(inventory)],
                                 ['acyclic','seen'],default='novel')
    frame['scaffold_novel'] = frame.scaffold_status.eq('novel').astype(float)
    frame['generic_novel'] = frame.generic_status.eq('novel').astype(float)
    frame['acyclic'] = frame.ring_type.eq('acyclic').astype(float)
    for ring in ('aromatic','nonaromatic','mixed'):
        frame[f'ring_{ring}'] = frame.ring_type.eq(ring).astype(float)
    frame['scaffold_train_drugs'] = frame.scaffold.map(train.scaffold.value_counts()).fillna(0).astype(int)
    frame.loc[frame.scaffold.eq(''),'scaffold_train_drugs'] = 0
    density = []
    for drug in frame.drug:
        similarities = np.asarray(DataStructs.BulkTanimotoSimilarity(fingerprints[drug],refs))
        density.append([int((similarities>=cutoff).sum()) for cutoff in (.40,.60)])
    density = np.asarray(density)
    frame[['neighbours_040','neighbours_060']] = density
    frame[DENSITY] = np.log1p(density)
    assert frame.neighbours_060.gt(0).eq(frame.group.eq('G1')).all()
    assert frame.neighbours_040.gt(0).eq(frame.group.ne('G3')).all()
    frame['mol_weight_scaled'] = frame.molecular_weight/100
    frame['on_bits_scaled'] = frame.fingerprint_on_bits/100
    return frame


def audit_pairs(rows, train, validation, test, audit):
    known, held = drug_ids(train), set(audit['held_out_drug_ids'])
    withheld = rows.ID1.isin(held) & rows.ID2.isin(held)
    double_cold = rows.loc[withheld].copy()
    assert (test.ID1.isin(held) ^ test.ID2.isin(held)).all()
    assert (test.ID1.isin(known) ^ test.ID2.isin(known)).all()
    assert len(double_cold)==audit['two_novel_rows']
    assert not set(double_cold.index)&(set(train.index)|set(validation.index)|set(test.index))
    exactly_one_held = rows.ID1.isin(held) ^ rows.ID2.isin(held)
    missing = rows[exactly_one_held & ~(rows.ID1.isin(known) ^ rows.ID2.isin(known))]
    assert len(missing)==audit['rows_without_trained_partner']
    cold = np.where(test.ID1.isin(held),test.ID1,test.ID2)
    freq = pd.Series(cold).value_counts()
    double_ids = np.sort(double_cold[['ID1','ID2']].to_numpy(dtype=str),axis=1)
    return double_cold, dict(
        train_drugs=len(known), assigned_heldout=len(held),
        single_cold_rows=len(test), single_cold_drugs=len(freq),
        double_cold_in_official_test=int((test.ID1.isin(held)&test.ID2.isin(held)).sum()),
        separate_double_cold_rows=len(double_cold),
        separate_double_cold_drugs=len(drug_ids(double_cold)),
        separate_double_cold_undirected_pairs=len(set(map(tuple,double_ids))),
        excluded_without_training_partner=len(missing),
        single_cold_drugs_with_multiple_rows=int(freq.gt(1).sum()),
        median_rows_per_unseen=float(freq.median()),
        max_rows_per_unseen=int(freq.max()),
        fraction_of_rows_for_top_10_unseen=float(freq.iloc[:10].sum()/len(test)))


@torch.inference_mode()
def infer(model, loader, device):
    model.to(device).eval()
    labels, probs = [], []
    for *inputs,y in loader:
        score = model.classify(*(x.to(device) for x in inputs))
        labels.append(y.numpy())
        probs.append(score.softmax(1).cpu().numpy())
    return np.concatenate(labels), np.concatenate(probs)


def double_scores(original, aligned, cohort, sa_graphs, molecules, device, batch):
    from dataset import DrugTypeDataset, DrugDataLoader
    from model import SA_DDI as SA_Model

    models = {}
    h = torch.load(original/'seed-0/best.pt',map_location='cpu',weights_only=True)
    model = HDN_DDI(**h['model_args'])
    model.load_state_dict(h['state_dict'])
    graphs, fragments = load_graphs(GRAPH_CACHE,drug_ids(cohort))
    models['HDN-DDI'] = infer(model,make_loader(cohort,CollateDrugPairs(graphs,fragments),batch),device)
    del model
    s = torch.load(aligned/'SA-DDI/seed-0/best.pt',map_location='cpu',weights_only=True)
    model = SA_Model(**s['model_args'])
    model.load_state_dict(s['state_dict'])
    models['SA-DDI'] = infer(model,DrugDataLoader(DrugTypeDataset(cohort,sa_graphs),
                                    batch_size=batch,shuffle=False),device)
    del model
    t = torch.load(aligned/'STNN-DDI-M/seed-0/best.pt',map_location='cpu',weights_only=True)
    model = STNN_DDI_M(**t['model_args'])
    model.load_state_dict(t['state_dict'])
    vectors = {}
    for drug in drug_ids(cohort):
        vector=np.zeros(167,dtype=np.float32)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecules[drug]),vector)
        vectors[drug]=vector
    loader=DataLoader(TensorDataset(
        torch.from_numpy(np.stack([vectors[d] for d in cohort.ID1])),
        torch.from_numpy(np.stack([vectors[d] for d in cohort.ID2])),
        torch.from_numpy(cohort.Y.to_numpy(copy=True))),batch_size=batch,shuffle=False)
    models['STNN-DDI-M'] = infer(model,loader,device)
    for labels,prob in models.values():
        np.testing.assert_array_equal(labels,cohort.Y)
        np.testing.assert_allclose(prob.sum(1),1,atol=2e-6,rtol=0)
    return {name:prob for name,(_,prob) in models.items()}


def performance(y, probs, events=None, weights=None):
    classes = np.unique(y) if events is None else events
    pred = probs.argmax(1)
    return dict(rows=len(y), events=len(classes),
        macro_f1=f1_score(y,pred,labels=classes,average='macro',sample_weight=weights,zero_division=0),
        macro_ap=float(np.mean([average_precision_score(y==c,probs[:,c],sample_weight=weights)
                              for c in classes])),
        error_rate=float(np.average(pred!=y,weights=weights)),
        mean_true_probability=float(np.average(probs[np.arange(len(y)),y],weights=weights)))


def severity_comparison(test_y, test_p, double_y, double_p):
    common = np.intersect1d(test_y,double_y)
    cohorts = [(test_y,test_p),(double_y,double_p)]
    common_labels = [y[np.isin(y,common)] for y,_ in cohorts]
    pooled = np.bincount(np.concatenate(common_labels),minlength=86).astype(float)
    standardized=[]
    for (y,p),labels in zip(cohorts,common_labels):
        counts=np.bincount(labels,minlength=86)
        keep=np.isin(y,common)
        standardized.append(performance(labels,p[keep],common,weights=pooled[labels]/counts[labels]))
    return dict(single_cold=performance(test_y,test_p),double_cold=performance(double_y,double_p),
                common_event_count=len(common),single_common=standardized[0],double_common=standardized[1])


def structure_models(frame, prob, draws):
    labels = frame.event.to_numpy()
    data = frame.assign(correct=(prob.argmax(1)==labels).astype(float),
                        true_probability=prob[np.arange(len(labels)),labels])
    full = [*CHEM_CONTROLS,*DENSITY,'scaffold_novel']

    def fit(sample, exposure='chemical_distance', controls=(), strata=EVENT_ROLE, step=.10, pair=False):
        return estimate(sample,exposure,strata,pair,np.random.default_rng(46318),draws,
                        adjusters=controls,exposure_step=step)
    ring = data.loc[data.scaffold.ne('')]
    same = data.loc[data.scaffold_status.eq('seen')]
    exact_keys = [*EVENT_ROLE,'scaffold']
    same_exact = same.loc[same.groupby(exact_keys).chemical_distance.transform('nunique').gt(1)]
    same_partner_keys = [*EVENT_ROLE,'partner']
    same_partner = data.loc[data.groupby(same_partner_keys).chemical_distance.transform('nunique').gt(1)]
    return dict(
        baseline=fit(data),
        scaffold_only=fit(data,controls=['scaffold_novel','acyclic']),
        chemistry_adjusted=fit(data,controls=[*CHEM_CONTROLS,'scaffold_novel']),
        full=fit(data,controls=full),
        full_pair_equal=fit(data,controls=full,pair=True),
        full_exact_partner=fit(same_partner,controls=full,strata=same_partner_keys),
        full_generic=fit(data,controls=[*CHEM_CONTROLS,*DENSITY,'generic_novel']),
        seen_scaffold_only=fit(same,controls=[*CHEM_CONTROLS,*DENSITY]),
        same_exact_seen_scaffold=fit(same_exact,controls=[*CHEM_CONTROLS,*DENSITY],strata=exact_keys),
        scaffold_novel_given_distance=fit(ring,exposure='scaffold_novel',
                                      controls=[*CHEM_CONTROLS,*DENSITY,'chemical_distance'],step=1),
        groups={group:performance(labels[ids],prob[ids])
                for group,ids in data.groupby('scaffold_status').indices.items()})


def main():
    parser=argparse.ArgumentParser()
    for key in ('original','hdn_scores','aligned','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--replicates',type=int,default=1000)
    args=parser.parse_args()
    sys.path.insert(0,str(SA_DDI))
    from dataset import load_drug_type_data,split_single_cold_drug_types
    rows,sa_graphs,_=load_drug_type_data(SA_DDI/'data/drugbank.tab',
                                        SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    splits,meta=split_single_cold_drug_types(rows,SEED)
    recorded=json.loads((args.original/'seed-0/split.json').read_text())
    assert audit_split(splits,meta)==recorded
    train,validation,test = splits
    double,pair_audit = audit_pairs(rows,train,validation,test,recorded)
    fp,sizes,molecules,descriptors = molecule_descriptors(drug_ids(rows))
    frame,groups = group_test_drugs(train,test,fp,sizes)
    ref = pd.read_csv(args.aligned/'comparison/drug-groups-0.csv')
    pd.testing.assert_frame_equal(groups,ref,check_exact=False,rtol=1e-12,atol=1e-12)
    drugs = scaffold_features(groups,drug_ids(train),fp,descriptors)
    args.out.mkdir(parents=True,exist_ok=True)
    drugs.to_csv(args.out/'single-drug-structure.csv',index=False)
    double[['ID1','ID2','Y']].to_csv(args.out/'double-cold-pairs.csv',index_label='row')
    config=json.loads((args.original/'config.json').read_text())
    scorer = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    double_prob = double_scores(args.original,args.aligned,double,sa_graphs,molecules,scorer,
                               config['evaluation_batch_size'])
    pred = {'HDN-DDI':load_frozen(args.hdn_scores/'split-0/init-0/B/scores.npz',test)}
    for name in ('SA-DDI','STNN-DDI-M'):
        pred[name],_=load_aligned(args.aligned/name,SEED,test,recorded,config)
    prev=json.loads((args.aligned/'comparison/metrics-0.json').read_text())
    y=test.Y.to_numpy()
    for name,p in pred.items():
        np.testing.assert_allclose(f1_score(y,p.argmax(1),average='macro'),
                                   prev[name]['full_macro_f1'],atol=1e-12)
    newcols=[col for col in drugs if col not in frame]+['drug']
    frame=frame.merge(drugs[newcols],on='drug',validate='many_to_one')
    np.testing.assert_array_equal(frame.row,test.index)
    frame['event']=y
    frame['train_event_support']=np.bincount(train.Y,minlength=86)[y]
    composition = {name:severity_comparison(y,p,double.Y.to_numpy(),double_prob[name]) for name,p in pred.items()}
    np.savez_compressed(args.out/'double-cold-scores.npz',row=double.index,y=double.Y,
                        **{name:p for name,p in double_prob.items()})
    write_json(args.out/'pair-composition.json',dict(counts=pair_audit,models=composition))
    structural_summary=dict(
        scaffolds=pd.crosstab(drugs.group,drugs.scaffold_status).to_dict(orient='index'),
        generic_scaffolds=pd.crosstab(drugs.group,drugs.generic_status).to_dict(orient='index'),
        ring_types=pd.crosstab(drugs.group,drugs.ring_type).to_dict(orient='index'),
        group_medians=drugs.groupby('group')[['molecular_weight','fingerprint_on_bits','neighbours_040',
                      'neighbours_060']].median().to_dict(orient='index'),
        median_similarity_by_scaffold_status=drugs.groupby('scaffold_status').chemical_similarity.median().to_dict())
    write_json(args.out/'scaffold-summary.json',structural_summary)
    effects={name:structure_models(frame,p,args.replicates) for name,p in pred.items()}
    write_json(args.out/'scaffold-effects.json',dict(
        seed=SEED,rdkit=rdBase.rdkitVersion,draws=args.replicates,
        protocol='Training-only chiral Morgan groups at unchanged cutoff 0.4/0.6; '
                 'typed and generic nonchiral Murcko scaffolds; acyclic separately; '
                 'Bayesian drug-cluster bootstrap with shared replicate seed across variants.',
        models=effects))
    print(f'Computed {len(test)} single-cold and {len(double)} separate double-cold predictions for three models.',flush=True)


if __name__=='__main__':
    main()

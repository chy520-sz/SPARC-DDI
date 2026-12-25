"""Published STNN-DDI(M) factors, scored with the common 86-way P4 task."""
import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_ddi86 import GRAPH_CACHE, SA_DDI, audit_split
from train_p4_aligned_sa import prepare_run, train_model


class STNN_DDI_M(nn.Module):
    """The authors' symmetric CP score with MACCS and rank 80."""

    def __init__(self, structures=167, relations=86, rank=80):
        super().__init__()
        self.structure_embedding = nn.Linear(structures,rank)
        self.interaction_embedding = nn.Linear(relations,rank)
        self.result = nn.Linear(rank,1)

    def classify(self, head, tail):
        drug_factors = self.structure_embedding(head)*self.structure_embedding(tail)
        relation_factors = self.interaction_embedding.weight + self.interaction_embedding.bias[:,None]
        relation_factors = relation_factors*self.result.weight.T
        return drug_factors@relation_factors + self.result.bias


def validate_score(model, features):
    left,right = features[:4].cuda(),features[4:8].cuda()
    rel=torch.eye(model.interaction_embedding.in_features,device='cuda')
    with torch.inference_mode():
        h=model.structure_embedding(left)
        t=model.structure_embedding(right)
        expected=model.result(h[:,None,:]*t[:,None,:]*model.interaction_embedding(rel)[None,:,:]).squeeze(-1)
        actual=model.classify(left,right)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(actual,model.classify(right,left),atol=0,rtol=0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('hdn_run',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--init',type=int,help='Training seed, independent of the data split')
    args=parser.parse_args()
    init=args.seed if args.init is None else args.init
    sys.path.insert(0,str(SA_DDI))
    from dataset import load_drug_type_data,split_single_cold_drug_types
    from metrics import compute_type_metrics

    config=json.loads((args.hdn_run/'config.json').read_text())
    rows,_,_=load_drug_type_data(SA_DDI/'data/drugbank.tab',SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    splits,source=split_single_cold_drug_types(rows,args.seed)
    audit=audit_split(splits,source)
    assert audit==json.loads((args.hdn_run/f'seed-{args.seed}/split.json').read_text())
    out=args.out/f'seed-{args.seed}'
    protocol=dict(
        epochs=config['epochs'],patience=config['patience'],batch_size=config['batch_size'],
        evaluation_batch_size=config['evaluation_batch_size'],lr=config['lr'],
        weight_decay=config['weight_decay'],decay=.96,initialization=init,split_seed=args.seed,
        feature='rdkit_MACCS_167',rank=80,symmetric=True,training_objective='86-way cross entropy',
        source_hdn=str(args.hdn_run.resolve()))
    if prepare_run(out,protocol,audit):
        return

    cache=pickle.loads(GRAPH_CACHE.read_bytes())
    drugs=sorted(set(rows.ID1)|set(rows.ID2))
    indices={drug:i for i,drug in enumerate(drugs)}
    bits=np.empty((len(drugs),167),dtype=np.float32)
    for i,drug in enumerate(drugs):
        mol=Chem.MolFromSmiles(cache[drug][0])
        if mol is None:
            raise ValueError(f'Invalid cached SMILES for {drug}')
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol),bits[i])
    assert bits.shape==(len(drugs),167)
    features=torch.from_numpy(bits)

    random.seed(init)
    np.random.seed(init)
    torch.manual_seed(init)
    model_args=dict(structures=167,relations=86,rank=80)
    model=STNN_DDI_M(**model_args).cuda()
    validate_score(model,features)
    loaders=[]
    for i,split in enumerate(splits):
        dataset=TensorDataset(features[split.ID1.map(indices).to_numpy()],
                              features[split.ID2.map(indices).to_numpy()],torch.from_numpy(split.Y.to_numpy(copy=True)))
        loaders.append(DataLoader(dataset,batch_size=config['batch_size'] if i==0 else config['evaluation_batch_size'],
                                  shuffle=i==0,generator=torch.Generator().manual_seed(init) if i==0 else None))
    train_model(model,model_args,loaders,out,config,compute_type_metrics,splits[2])


if __name__=='__main__':
    main()

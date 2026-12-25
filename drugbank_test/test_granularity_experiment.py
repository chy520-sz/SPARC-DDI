"""HDN-DDI granularity interventions with paired, drug-clustered evaluation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from train_ddi86 import (HDN_DDI, CollateDrugPairs, GRAPH_CACHE, SA_DDI, load_graphs,
                         make_loader, run_batches, audit_split, write_json)


def make_collator(graphs, arm, seed):
    selected, modified = {}, {}
    audit = dict(drugs=len(graphs),fallback=0,changed=0)
    for drug, graph in graphs.items():
        atoms = torch.where(graph.y==0)[0]
        fragments = torch.where(graph.y==1)[0]
        if not len(atoms):
            atoms = fragments
            audit['fallback'] += 1
        else:
            src,dst = graph.edge_index
            forward = (graph.y[src]==0)&(graph.y[dst]==1)
            reverse = (graph.y[src]==1)&(graph.y[dst]==0)
            edges=list(zip(src[forward].tolist(),dst[forward].tolist()))
            assert sorted(zip(dst[reverse].tolist(),src[reverse].tolist()))==sorted(edges)
            degree=torch.bincount(src[forward],minlength=graph.num_nodes)[atoms]
            for name,flag in [("overlapping",(degree>1).any()),("unassigned",(degree==0).any())]:
                audit[name]=audit.get(name,0)+int(flag)
            if arm in ("D", "C-shuffle"):
                rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}/{drug}".encode()).digest()[:8],"little"))
                mapping=torch.arange(graph.num_nodes)
                for val in degree.unique():
                    ids=atoms[degree==val]
                    mapping[ids]=torch.tensor(rng.permutation(ids.numpy()))
                graph=graph.clone()
                graph.edge_index[0,forward]=mapping[src[forward]]
                graph.edge_index[1,reverse]=mapping[dst[reverse]]
                new=list(zip(mapping[src[forward]].tolist(),dst[forward].tolist()))
                audit["changed"]+=int(sorted(new)!=sorted(edges))
        nodes={'A':atoms,'B':fragments,'C':torch.unique(torch.cat((atoms,fragments))),'D':fragments}
        selected[drug]=nodes['C' if arm=='C-shuffle' else arm].tolist()
        modified[drug]=graph
    return CollateDrugPairs(modified,selected),audit


def train(splits,collate,seed,path,epochs,batch):
    train,valid,test=splits
    torch.manual_seed(seed)
    model=HDN_DDI(in_features=collate.features.shape[1],hidd_dim=128,kge_dim=128,rel_total=86,
                  heads_out_feat_params=[64]*6,blocks_params=[2]*6,inter_self_loops=False,reuse_self_loops=True).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=.96)
    loss=torch.nn.CrossEntropyLoss()
    loader=make_loader(train,collate,batch,seed)
    valid_loader=make_loader(valid,collate,batch)
    best=(-1,-np.inf)
    history=[]
    for epoch in range(1,epochs+1):
        tl,_,_=run_batches(model,loader,loss,'cuda',opt)
        sched.step()
        vl,p,y=run_batches(model,valid_loader,loss,'cuda')
        score=(f1_score(y,p.argmax(1),average='macro'),-vl)
        if score>best:
            best,chosen=score,epoch
            torch.save(model.state_dict(),path/'best.pt')
            np.save(path/'validation_recall.npy',np.bincount(y[p.argmax(1)==y],minlength=86)/np.bincount(y,minlength=86))
        history.append([epoch,tl,vl,score[0]])
        print(path,epoch,score[0],flush=True)
    model.load_state_dict(torch.load(path/'best.pt',weights_only=True))
    _,p,y=run_batches(model,make_loader(test,collate,batch),loss,'cuda')
    np.testing.assert_array_equal(y,test.Y)
    np.savez_compressed(path/'scores.npz',row=test.index,y=y,p=p)
    write_json(path/'training.json',dict(params=sum(a.numel() for a in model.parameters()),best_epoch=chosen,history=history))


def evaluate(path,splits,audit,seed):
    train,valid,test=splits
    drug=np.where(test.ID1.isin(audit['held_out_drug_ids']),test.ID1,test.ID2)
    drugs,g=np.unique(drug,return_inverse=True)
    rng=np.random.default_rng(313+seed)
    counts=rng.multinomial(len(drugs),np.full(len(drugs),1/len(drugs)),size=1000)
    counts=torch.tensor(np.vstack([np.ones(len(drugs)),counts]),device='cuda',dtype=torch.float32)
    freq=np.bincount(train.Y,minlength=86)
    rare=np.argsort(freq,kind='stable')[:22]
    low=np.argsort(np.load(path/'A/validation_recall.npy'),kind='stable')[:22]
    results={}
    recall_table=[]
    for arm in 'ABCD':
        saved=np.load(path/arm/'scores.npz')
        np.testing.assert_array_equal(saved['row'],test.index)
        p,y=saved['p'],saved['y']
        pred=p.argmax(1)
        totals=torch.zeros((len(counts),4),device='cuda',dtype=torch.float64)
        for r in range(86):
            truth=y==r
            yes=pred==r
            def group_sum(mask):
                return counts@torch.tensor(np.bincount(g[mask],minlength=len(drugs)),device='cuda',dtype=torch.float32)
            pos,guessed,tp=map(group_sum,(truth,yes,truth&yes))
            recall=tp/pos.clamp_min(1)
            totals[:,0]+=2*tp/(pos+guessed).clamp_min(1)/86
            totals[:,2]+=recall/len(rare) if r in rare else 0
            if r in low:
                totals[:,3]+=recall/len(low)
            recall_table.append(dict(arm=arm,event=r+1,train=int(freq[r]),test=int(truth.sum()),low_validation=r in low,rare=r in rare,recall=recall[0].item(),recall_lo=torch.quantile(recall[1:],.025).item(),recall_hi=torch.quantile(recall[1:],.975).item()))
            order=np.argsort(-p[:,r],kind='stable')
            label=torch.tensor(truth[order],device='cuda')
            group=torch.tensor(g[order],device='cuda')
            ends=np.flatnonzero(np.r_[p[order[:-1],r]!=p[order[1:],r],True])
            end=torch.tensor(ends,device='cuda')
            for k in range(0,len(counts),32):
                wt=counts[k:k+32,group]
                hits=(wt*label).cumsum(1)[:,end]
                rank=wt.cumsum(1)[:,end]
                inc=torch.diff(hits,prepend=torch.zeros_like(hits[:,:1]),dim=1)
                totals[k:k+32,1]+=(inc*hits/rank.clamp_min(1)).sum(1)/pos[k:k+32].clamp_min(1)/86
        results[arm]=totals.cpu().numpy()
    rec=pd.DataFrame(recall_table)
    rec.to_csv(path/'recall.csv',index=False)
    def describe(v):
        return {m:[float(col[0]),*np.quantile(col[1:],[.025,.975]).tolist()] for m,col in zip(['macro_F1','macro_AP','rare_recall','low_recall'],v.T)}
    write_json(path/'results.json',{**{a:describe(v) for a,v in results.items()},
        **{a+'-'+b:describe(results[a]-results[b]) for a,b in [('B','A'),('C','A'),('D','A'),('B','D'),('C','D')]}})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('original',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--epochs',type=int,default=4)
    parser.add_argument('--batch',type=int,default=64)
    args=parser.parse_args()
    sys.path.insert(0,str(SA_DDI))
    from dataset import load_drug_type_data,split_single_cold_drug_types
    rows,_,_=load_drug_type_data(SA_DDI/'data/drugbank.tab',SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    graphs,_=load_graphs(GRAPH_CACHE,set(rows.ID1)|set(rows.ID2))
    for seed in (0,1):
        splits,source=split_single_cold_drug_types(rows,seed)
        audit=audit_split(splits,source)
        assert audit==json.loads((args.original/f'seed-{seed}/split.json').read_text())
        root=args.out/f'seed-{seed}'
        for arm in 'ABCD':
            path=root/arm
            path.mkdir(parents=True,exist_ok=True)
            collate,stats=make_collator(graphs,arm,seed)
            print(arm,stats,flush=True)
            write_json(path/'graph.json',stats)
            if not (path/'training.json').exists():
                train(splits,collate,seed,path,args.epochs,args.batch)
        evaluate(root,splits,audit,seed)



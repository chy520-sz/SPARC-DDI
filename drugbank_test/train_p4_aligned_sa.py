"""Train the existing SA-DDI DDI86 model with the archived HDN-DDI budget."""
import argparse
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from long_granularity import save_checkpoint
from train_ddi86 import SA_DDI, audit_split, write_json


def prepare_run(out, protocol, audit):
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (('split.json', audit), ('protocol.json', protocol)):
        path = out/name
        if path.is_file():
            recorded = json.loads(path.read_text())
            if any(data.get(key) != value for key, value in recorded.items()):
                raise ValueError(f'Run configuration differs from {path}')
        else:
            write_json(path, data)
    return (out/'metrics.json').is_file() and (out/'scores.npz').is_file()


def epoch(model, loader, criterion, optimizer=None):
    model.train(optimizer is not None)
    losses = torch.zeros((), device='cuda', dtype=torch.float64)
    probs, labels = [], []
    rows = 0
    with torch.set_grad_enabled(optimizer is not None):
        for *inputs, targets in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model.classify(*(value.cuda() for value in inputs))
            loss = criterion(logits, targets.cuda())
            if optimizer is None:
                probs.append(logits.softmax(1).cpu().numpy())
                labels.append(targets.numpy())
            else:
                loss.backward()
                optimizer.step()
            losses.add_(loss.detach(), alpha=len(targets))
            rows += len(targets)
    return float(losses/rows), np.concatenate(probs) if probs else None, np.concatenate(labels) if labels else None


def train_model(model, model_args, loaders, out, config, score, split):
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.96)
    checkpoint = out/'last.pt'
    history, best, best_model = [], None, None
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        loaders[0].generator.set_state(state['loader_rng'])
        history, best, best_model = state['history'], state['best'], state['best_model']

    for number in range(len(history)+1,config['epochs']+1):
        if best is not None and number-1-best['epoch'] >= config['patience']:
            break
        start = perf_counter()
        loss,_,_ = epoch(model,loaders[0],criterion,optimizer)
        vloss,prob,y = epoch(model,loaders[1],criterion)
        val=dict(loss=vloss, **score(prob,y))
        if best is None or (val['F1'],-vloss)>(best['F1'],-best['loss']):
            best=dict(epoch=number, **val)
            best_model={name:tensor.detach().to('cpu',copy=True) for name,tensor in model.state_dict().items()}
        history.append(dict(epoch=number,train_loss=loss,validation=val,seconds=perf_counter()-start))
        scheduler.step()
        save_checkpoint(checkpoint,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            loader_rng=loaders[0].generator.get_state(),history=history,best=best,best_model=best_model))
        print(f'{type(model).__name__} epoch {number} validation F1={val["F1"]:.5f} loss={loss:.5f}',flush=True)

    model.load_state_dict(best_model)
    save_checkpoint(out/'best.pt',dict(model_args=model_args,state_dict=best_model,epoch=best['epoch']))
    loss,prob,y=epoch(model,loaders[2],criterion)
    np.testing.assert_array_equal(y,split.Y)
    np.savez_compressed(out/'scores.npz',row=split.index,y=y,p=prob)
    results=dict(test=dict(loss=loss,**score(prob,y)),best=best,history=history)
    write_json(out/'metrics.json',results)
    print(results['test'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('hdn_run',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--init',type=int,help='Training seed, independent of the data split')
    args=parser.parse_args()
    init=args.seed if args.init is None else args.init
    sys.path.insert(0,str(SA_DDI))
    from dataset import DrugDataLoader,DrugTypeDataset,load_drug_type_data,split_single_cold_drug_types
    from metrics import compute_type_metrics
    from model import SA_DDI as SA_Model

    config=json.loads((args.hdn_run/'config.json').read_text())
    rows,graphs,_=load_drug_type_data(SA_DDI/'data/drugbank.tab',
                                    SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    splits,source=split_single_cold_drug_types(rows,args.seed)
    audit=audit_split(splits,source)
    assert audit==json.loads((args.hdn_run/f'seed-{args.seed}/split.json').read_text())
    dest=args.out/f'seed-{args.seed}'
    protocol=dict(epochs=config['epochs'],patience=config['patience'],
        batch_size=config['batch_size'],evaluation_batch_size=config['evaluation_batch_size'],
        lr=config['lr'],weight_decay=config['weight_decay'],decay=.96,n_iter=10,
        source_hdn=str(args.hdn_run.resolve()),initialization=init,split_seed=args.seed)
    if prepare_run(dest,protocol,audit):
        return
    random.seed(init)
    np.random.seed(init)
    torch.manual_seed(init)
    train,valid,test=splits
    data=graphs[train.ID1.iloc[0]]
    model_args=dict(in_dim=data.x.size(1),edge_in_dim=data.edge_attr.size(1),n_iter=10)
    model=SA_Model(**model_args).cuda()
    loaders=[DrugDataLoader(DrugTypeDataset(train,graphs),batch_size=config['batch_size'],shuffle=True,
        generator=torch.Generator().manual_seed(init),drop_last=len(train)%config['batch_size']==1)]
    loaders.extend(DrugDataLoader(DrugTypeDataset(s,graphs),batch_size=config['evaluation_batch_size'],
                                  shuffle=False) for s in (valid,test))
    train_model(model,model_args,loaders,dest,config,compute_type_metrics,test)


if __name__=='__main__':
    main()

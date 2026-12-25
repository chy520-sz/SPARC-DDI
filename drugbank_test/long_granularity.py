"""Long-budget official B vs real and shuffled joint interactions."""
import argparse
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from test_granularity_experiment import make_collator
from train_ddi86 import (SA_DDI, GRAPH_CACHE, HDN_DDI, audit_split, load_graphs,
                         make_loader, run_batches, write_json)


def save_checkpoint(path, state):
    pending = path.with_suffix('.tmp')
    torch.save(state, pending)
    pending.replace(path)


def fit(model, splits, collate, init, out, cfg, score, *, fixed_epoch=None, training_loss=None,
        validation_loss=None, prediction_transform=None, selection_key='F1'):
    train, valid, _ = splits
    batch, eval_batch = cfg['batch_size'], cfg['evaluation_batch_size']
    train_loader = make_loader(train, collate, batch, init)
    valid_loader = make_loader(valid, collate, eval_batch)
    loss = torch.nn.CrossEntropyLoss()
    objective = loss if training_loss is None else training_loss
    validation_objective = loss if validation_loss is None else validation_loss
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.96)
    state_path = out/'last.pt'
    history, best, best_model, start = [], None, None, 1
    stop_epoch = None
    if fixed_epoch is not None and not 1 <= fixed_epoch <= cfg['epochs']:
        raise ValueError('Fixed epoch must lie within the training budget')
    if state_path.is_file():
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        train_loader.generator.set_state(state['loader_rng'])
        history, best, start = state['history'], state['best'], state['epoch']+1
        stop_epoch = state.get('early_stop_epoch')
        best_model = state.get('best_model')
        if best_model is None:
            best_model = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    if stop_epoch is None and best and start-1-best['epoch'] >= cfg['patience']:
        stop_epoch = start-1
    if fixed_epoch is not None and start > fixed_epoch and not (out/'fixed.pt').is_file():
        raise ValueError(f'Training has passed {fixed_epoch} without a saved fixed-step checkpoint')
    budget = cfg['epochs'] if stop_epoch is None else max(stop_epoch, fixed_epoch or 0)
    for epoch in range(start, budget+1):
        t0 = perf_counter()
        train_loss, _, _ = run_batches(model, train_loader, objective, 'cuda', optimizer)
        val_loss, p, y = run_batches(model, valid_loader, validation_objective, 'cuda', prediction_transform=prediction_transform)
        val = dict(loss=val_loss, **score(p,y))
        if stop_epoch is None and (best is None or (val[selection_key], -val_loss) > (best[selection_key], -best['loss'])):
            best = dict(epoch=epoch, **val)
            best_model = {key: tensor.detach().to('cpu', copy=True)
                          for key, tensor in model.state_dict().items()}
        history.append(dict(epoch=epoch, train_loss=train_loss, validation=val, seconds=perf_counter()-t0))
        scheduler.step()
        if epoch == fixed_epoch:
            save_checkpoint(out/'fixed.pt', model.state_dict())
        if stop_epoch is None and epoch-best['epoch'] >= cfg['patience']:
            stop_epoch = epoch
        save_checkpoint(state_path, dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), cpu_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all(), loader_rng=train_loader.generator.get_state(),
                         history=history,best=best,best_model=best_model,early_stop_epoch=stop_epoch))
        print(out, epoch, round(val[selection_key], 5), flush=True)
        if stop_epoch is not None and epoch >= (fixed_epoch or 0):
            break
    save_checkpoint(out/'best.pt', best_model)
    model.load_state_dict(best_model)
    result = dict(best=best, history=history)
    if fixed_epoch is not None:
        result.update(fixed_epoch=fixed_epoch, fixed_steps=fixed_epoch*len(train_loader),
                      early_stop_epoch=stop_epoch or len(history))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('original',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--multi-seed', action='store_true', help='Enable the additional paired seeds after review.')
    args=parser.parse_args()
    schedule = {0: (0, 100), 1: (1, 101)} if args.multi_seed else {0: (0,)}
    cfg=json.loads((args.original/'config.json').read_text())
    sys.path.insert(0,str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    from metrics import compute_type_metrics
    rows, _, _=load_drug_type_data(SA_DDI/'data/drugbank.tab', SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    graphs, _=load_graphs(GRAPH_CACHE,set(rows.ID1)|set(rows.ID2))
    args.out.mkdir(parents=True,exist_ok=True)
    write_json(args.out/'protocol.json',dict(epochs=cfg['epochs'],patience=cfg['patience'],
        batch=cfg['batch_size'],eval_batch=cfg['evaluation_batch_size'],
        baseline=str(args.original.resolve()), split_seeds=list(schedule),
        init_seeds=list(schedule.values()), shuffle_seeds=[[4000+i for i in seeds] for seeds in schedule.values()]))
    for split, seeds in schedule.items():
        splits, audit=split_single_cold_drug_types(rows,split)
        original=args.original/f'seed-{split}'
        assert audit_split(splits,audit)==json.loads((original/'split.json').read_text())
        checkpoint=torch.load(original/'best.pt',map_location='cpu',weights_only=True)
        test=splits[2]
        for init in seeds:
            for arm in ('B','C','C-shuffle'):
                out=args.out/f'split-{split}'/f'init-{init}'/arm
                out.mkdir(parents=True,exist_ok=True)
                if (out/'metrics.json').is_file() and (out/'scores.npz').is_file():
                    continue
                random.seed(init)
                np.random.seed(init)
                torch.manual_seed(init)
                collate, stats=make_collator(graphs,arm,4000+init)
                write_json(out/'graph.json',stats)
                model=HDN_DDI(**checkpoint['model_args']).cuda()
                if arm=='B' and init==split:
                    model.load_state_dict(checkpoint['state_dict'])
                    reference=json.loads((original/'metrics.json').read_text())
                    history=dict(source=str(original/'best.pt'),best_epoch=checkpoint['epoch'])
                else:
                    history=fit(model,splits,collate,init,out,cfg,compute_type_metrics)
                _,p,y=run_batches(model,make_loader(test,collate,cfg['evaluation_batch_size']),torch.nn.CrossEntropyLoss(),'cuda')
                scores=compute_type_metrics(p,y)
                if 'source' in history:
                    np.testing.assert_allclose(scores['F1'],reference['test']['F1'],atol=1e-5,rtol=0)
                np.testing.assert_array_equal(y,test.Y)
                np.savez_compressed(out/'scores.npz',row=test.index,y=y,p=p)
                write_json(out/'metrics.json',dict(test=scores, **history))
                print(out,'test',scores,flush=True)


if __name__=='__main__':
    main()


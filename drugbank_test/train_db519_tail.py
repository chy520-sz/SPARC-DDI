"""Train the two missing DrugBank 5.1.9 classification backbones on archived splits."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

import evaluate_external_db519 as db
from train_ddi86 import LDAMLoss, training_objective


OUT = db.OUT.parent / 'external-db519-tail'
ARMS = {'effective-focal': 'linear', 'ldam-drw': 'linear', db.LA: 'loglinear'}


def verified_case(rows, seed):
    case = db.split_data(rows, seed)
    path = db.OUT / f'seed-{seed}' / 'protocol.json'
    protocol = db.read_json(path)
    if case[3] != protocol['split'] or protocol['model'] != db.MODEL or protocol['smoke']:
        raise ValueError(f'External split or architecture changed for seed {seed}')
    db.assert_artifact(db.ZIP, protocol['inputs']['source'])
    db.assert_artifact(db.OUT / 'db519_graphs.json', protocol['inputs']['graphs'])
    return case, protocol['inputs']


def train(folder, seed, arm, graphs, parts, executor, stamp):
    train, warm = parts['train'], parts['warm_val']
    counts = np.bincount(train.Y, minlength=db.C)
    # Only supported classes contribute to the normalizer and maximum margin.
    observed = counts > 0
    criterion, params = training_objective(arm, counts[observed], 'cuda', drw_start_epoch=19)
    # Remap labels and permute logits together, retaining all 142 softmax outputs.
    order = torch.as_tensor(np.argsort(~observed, kind='stable'), device='cuda')
    remap = order.argsort()
    data = (*db.edge_arrays(graphs, train), train.Y.to_numpy(dtype=np.int64))
    warm_pairs = db.edge_arrays(graphs, warm)
    torch.manual_seed(seed)
    model = db.HDN_DDI(**db.MODEL, rel_total=db.C).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0005, fused=True)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.96)
    last, best_path = folder / 'last.pt', folder / 'best.pt'
    history, best = [], 0
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['lock'] != stamp:
            raise ValueError('Checkpoint protocol changed')
        history, best = state['history'], state['best']
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
    for epoch in range(len(history)+1, 31):
        if len(history)-best >= 8 and (arm != 'ldam-drw' or len(history) >= 26):
            break
        if isinstance(criterion, LDAMLoss):
            criterion.set_epoch(epoch)
        model.train()
        torch.manual_seed(seed+epoch)
        rng = np.random.default_rng([519, seed, epoch])
        losses = []
        for batch, labels in db.batches(graphs, db.training_order(data, rng, None), executor):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = db.classify(model, batch)
            loss = criterion(logits[:, order], remap[torch.as_tensor(labels, device='cuda')])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        mean_loss = float(torch.stack(losses).mean())
        if not np.isfinite(mean_loss):
            raise ValueError('Nonfinite training loss')
        p = db.infer(model, graphs, warm_pairs, executor, False)
        score = float(f1_score(warm.Y, p.argmax(1), labels=np.unique(warm.Y), average='macro', zero_division=0))
        if not best or score > history[best-1]['warm_f1']:
            best = epoch
            db.save_torch(best_path, dict(model=model.state_dict(), epoch=epoch, lock=stamp))
        history.append(dict(epoch=epoch, warm_f1=score, loss=mean_loss))
        scheduler.step()
        db.save_torch(last, dict(lock=stamp, history=history, best=best, model=model.state_dict(),
                                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()))
        print(seed, arm, epoch, mean_loss, score, flush=True)
    saved = torch.load(best_path, map_location='cpu', weights_only=True)
    assert saved['epoch'] == best and saved['lock'] == stamp
    model.load_state_dict(saved['model'])
    return model, dict(history=history, best=best, counts=counts.tolist(), parameters=params,
                       supported=np.flatnonzero(observed).tolist(), checkpoint=db.fingerprint(best_path))


def main():
    rows, mols, source = db.dataset()
    graphs = db.build_graphs(mols, source)
    with ThreadPoolExecutor(max_workers=1) as executor:
        for seed in db.SEEDS:
            case, inputs = verified_case(rows, seed)
            parts = case[0]
            for arm in ARMS:
                folder = OUT / f'seed-{seed}' / arm
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / 'protocol.json'
                lock = dict(split=case[3], inputs=inputs, arm=arm, model=db.MODEL,
                            trainer=db.fingerprint(db.Path(__file__)))
                if path.exists() and db.read_json(path) != lock:
                    raise ValueError('Protocol changed')
                db.save_json(path, lock)
                stamp = db.fingerprint(path)['sha256']
                if (folder / 'history.json').exists():
                    continue
                if arm == db.LA:
                    original = db.OUT / f'seed-{seed}'
                    checkpoint = original / f'{arm}-best.pt'
                    meta = db.read_json(original / f'cold_val-{arm}.json')
                    db.assert_artifact(checkpoint, meta['inputs']['checkpoint'])
                    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                    assert saved['lock'] == db.fingerprint(original / 'protocol.json')['sha256']
                    model = db.HDN_DDI(**db.MODEL, rel_total=db.C).cuda()
                    model.load_state_dict(saved['model'])
                    evidence = dict(best=saved['epoch'], checkpoint=db.fingerprint(checkpoint))
                else:
                    model, evidence = train(folder, seed, arm, graphs, parts, executor, stamp)
                for key in ('cold_val', 'cold_test'):
                    frame = parts[key]
                    p = db.infer(model, graphs, db.edge_arrays(graphs, frame), executor, False)
                    np.savez_compressed(folder / f'{key}.npz', row=frame.index.to_numpy(), p=p)
                db.save_json(folder / 'history.json', dict(evidence, lock=stamp))
                del model


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()

"""Train leak-free per-seed inner cold-validation HDN-DDI backbones for MetaStack refitting."""

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits

from audit_p42_repeat import read_json
from evaluate_open_set_screening import ARCHIVE, SEEDS
from p8_mechanism_sources import fingerprint
from train_ddi86 import (
    GRAPH_CACHE,
    NUM_RELATIONS,
    SA_DDI,
    CollateDrugPairs,
    HDN_DDI,
    LDAMLoss,
    audit_split,
    frequency_recall,
    load_graphs,
    training_objective,
    write_json,
)

HERE = Path(__file__).resolve().parent
FROZEN = ARCHIVE / 'frozen-three-seeds'
OUT = ARCHIVE / 'metastack-long-tail-three-seeds' / 'inner-backbones'
LOSSES = ('ce', 'effective-focal', 'logit-adjusted', 'ldam-drw')
CLASSES = np.arange(NUM_RELATIONS)


def hash_index(frame):
    return hashlib.sha256(frame.index.to_numpy(dtype='<i8').tobytes()).hexdigest()


def frozen_split_path(seed):
    path, = (FROZEN / f'seed-{seed}' / 'hdn').glob(f'run-*/seed-{seed}/split.json')
    return path


def make_inner_split(train, warm_val, test, seed, ratio=0.15):
    """Deterministically partition outer train drugs into inner_known (~85%) and inner_cold (~15%)."""
    known = np.array(sorted(set(train.ID1) | set(train.ID2)))
    test_cold = (set(test.ID1) | set(test.ID2)) - set(known)
    n_cold = round(len(known) * ratio)
    for attempt in range(500):
        rng = np.random.default_rng([8601, seed, attempt])
        perm = rng.permutation(known)
        inner_cold = np.sort(perm[:n_cold])
        inner_known = np.sort(perm[n_cold:])
        known_set, cold_set = set(inner_known), set(inner_cold)
        h_in, t_in = train.ID1.isin(known_set), train.ID2.isin(known_set)
        inner_train = train[h_in & t_in]
        counts = np.bincount(inner_train.Y, minlength=NUM_RELATIONS)
        if counts.min() >= 1:
            h_co, t_co = train.ID1.isin(cold_set), train.ID2.isin(cold_set)
            inner_cold_val = train[(h_in & t_co) | (t_in & h_co)]
            inner_warm_val = warm_val[warm_val.ID1.isin(known_set) & warm_val.ID2.isin(known_set)]
            # Strict zero-leakage assertions against outer test
            assert not (known_set & cold_set)
            assert not ((known_set | cold_set) & test_cold)
            assert not set(inner_train.index) & set(test.index)
            assert not set(inner_cold_val.index) & set(test.index)
            assert not set(inner_warm_val.index) & set(test.index)
            audit = dict(
                outer_seed=int(seed),
                inner_rng=[8601, int(seed), int(attempt)],
                inner_ratio=ratio,
                inner_known_drugs=inner_known.tolist(),
                inner_cold_drugs=inner_cold.tolist(),
                outer_test_cold_overlap=0,
                split_sizes=dict(
                    inner_train=len(inner_train),
                    inner_warm_val=len(inner_warm_val),
                    inner_cold_val=len(inner_cold_val),
                ),
                row_index_sha256=dict(
                    inner_train=hash_index(inner_train),
                    inner_warm_val=hash_index(inner_warm_val),
                    inner_cold_val=hash_index(inner_cold_val),
                ),
                inner_train_min_class_count=int(counts.min()),
                inner_cold_val_observed_classes=int(inner_cold_val.Y.nunique()),
            )
            return inner_train, inner_warm_val, inner_cold_val, audit
    raise RuntimeError(f'Failed to find full-class inner split for seed {seed}')


def batch_iterator(collate, rows, batch_size, seed, executor, max_steps=None):
    h = rows.ID1.map(collate.drug_indices).to_numpy(dtype=np.int64)
    t = rows.ID2.map(collate.drug_indices).to_numpy(dtype=np.int64)
    y = rows.Y.to_numpy(dtype=np.int64)
    if seed is not None:
        order = np.random.default_rng(seed).permutation(len(y))
        h, t, y = h[order], t[order], y[order]

    def chunks():
        for step, i in enumerate(range(0, len(y), batch_size), start=1):
            if max_steps is not None and step > max_steps:
                break
            yield h[i:i + batch_size], t[i:i + batch_size], y[i:i + batch_size]

    it = chunks()
    pending = []
    for _ in range(4):
        try:
            hh, tt, yy = next(it)
        except StopIteration:
            break
        pending.append((executor.submit(collate.indexed, hh, tt), yy))
    while pending:
        future, yy = pending.pop(0)
        try:
            hh, tt, next_y = next(it)
            pending.append((executor.submit(collate.indexed, hh, tt), next_y))
        except StopIteration:
            pass
        yield future.result(), yy


@torch.inference_mode()
def evaluate_split(model, collate, rows, batch_size, executor, device, max_steps=None):
    model.eval()
    probs, ys = [], []
    loss_sum, count = 0.0, 0
    for batch, yy in batch_iterator(collate, rows, batch_size, None, executor, max_steps=max_steps):
        head, tail, cross = (g.to(device, non_blocking=True) for g in batch)
        target = torch.as_tensor(yy, device=device, dtype=torch.long)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model.classify(head, tail, cross)
        logits = logits.float()
        loss = torch.nn.functional.cross_entropy(logits, target, reduction='sum')
        loss_sum += float(loss.item())
        count += len(yy)
        probs.append(logits.softmax(dim=1).cpu().numpy().astype(np.float32))
        ys.append(yy)
    p = np.concatenate(probs, axis=0)
    y = np.concatenate(ys, axis=0)
    pred = p.argmax(axis=1)
    acc = float((pred == y).mean())
    f1 = float(f1_score(y, pred, labels=CLASSES, average='macro', zero_division=0))
    observed = np.unique(y)
    ap = float(average_precision_score(y[:, None] == observed, p[:, observed], average='macro') * len(observed) / NUM_RELATIONS)
    return dict(loss=loss_sum / count, F1=f1, AUPR=ap, Accuracy=acc), p, y


def is_completed(arm_dir, audit):
    metrics_path = arm_dir / 'metrics.json'
    split_path = arm_dir / 'inner-split.json'
    cold_path = arm_dir / 'inner-cold-val-scores.npz'
    warm_path = arm_dir / 'inner-warm-scores.npz'
    if not (metrics_path.is_file() and split_path.is_file() and cold_path.is_file() and warm_path.is_file()):
        return False
    return read_json(split_path) == audit


def train_arm(seed, loss_name, splits, audit, collate, arm_dir, args, executor):
    inner_train, inner_warm, inner_cold, _ = splits
    arm_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke_test and not args.force and is_completed(arm_dir, audit):
        m = read_json(arm_dir / 'metrics.json')
        print(f'[SKIP] seed-{seed} {loss_name}: already completed (best_ep={m["best_epoch"]}, '
              f'cold_F1={m["inner_cold_val"]["F1"]*100:.2f}%, cold_Acc={m["inner_cold_val"]["Accuracy"]*100:.2f}%)',
              flush=True)
        return m

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device('cuda')

    model_args = dict(
        in_features=collate.features.shape[1],
        hidd_dim=128,
        kge_dim=128,
        rel_total=NUM_RELATIONS,
        heads_out_feat_params=[64] * 6,
        blocks_params=[2] * 6,
        inter_self_loops=False,
        reuse_self_loops=True,
    )
    model = HDN_DDI(**model_args).to(device)
    counts = np.bincount(inner_train.Y, minlength=NUM_RELATIONS)
    drw_start = args.drw_start_epoch
    criterion, loss_meta = training_objective(
        loss_name, counts, device,
        la_tau=0.5, ldam_max_m=5.0, ldam_s=1.0,
        drw_start_epoch=drw_start, drw_beta=0.99,
    )
    earliest_stop = (drw_start + args.patience - 1) if loss_name == 'ldam-drw' else 1
    if loss_name == 'ldam-drw':
        loss_meta['early_stopping'] = dict(
            patience=args.patience,
            earliest_patience_stop_epoch=earliest_stop,
        )

    write_json(arm_dir / 'inner-split.json', audit)
    write_json(arm_dir / 'training-loss.json', dict(
        name=loss_name,
        class_counts=counts.tolist(),
        parameters=loss_meta,
        validation_loss='ce',
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
    ))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=True)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.96)

    best_path = arm_dir / 'best.pt'
    last_path = arm_dir / 'last.pt'
    history = []
    best_epoch, best_val = None, None
    start_epoch = 1

    if not args.smoke_test and not args.force and last_path.is_file() and best_path.is_file():
        state = torch.load(last_path, map_location='cpu', weights_only=True)
        if state.get('inner_split_sha256') == audit['row_index_sha256']['inner_train'] and state.get('loss') == loss_name:
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            history = state['history']
            best_epoch = state['best_epoch']
            best_val = state['best_val']
            start_epoch = len(history) + 1
            print(f'[RESUME] seed-{seed} {loss_name} from epoch {start_epoch}', flush=True)

    max_epochs = 1 if args.smoke_test else args.epochs
    max_steps = 8 if args.smoke_test else None
    eval_steps = 4 if args.smoke_test else None

    for epoch in range(start_epoch, max_epochs + 1):
        t0 = perf_counter()
        if isinstance(criterion, LDAMLoss):
            criterion.set_epoch(epoch)
        model.train()
        loss_sum, n_seen = 0.0, 0
        for batch, yy in batch_iterator(collate, inner_train, args.batch_size, [seed, epoch], executor, max_steps=max_steps):
            optimizer.zero_grad(set_to_none=True)
            head, tail, cross = (g.to(device, non_blocking=True) for g in batch)
            target = torch.as_tensor(yy, device=device, dtype=torch.long)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model.classify(head, tail, cross)
            loss = criterion(logits.float(), target)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().item()) * len(yy)
            n_seen += len(yy)
        train_loss = loss_sum / n_seen
        val_metrics, _, _ = evaluate_split(model, collate, inner_warm, args.eval_batch_size, executor, device, max_steps=eval_steps)
        elapsed = perf_counter() - t0
        record = dict(
            epoch=epoch,
            train_loss=train_loss,
            seconds=elapsed,
            validation=val_metrics,
        )
        if loss_name == 'ldam-drw':
            record['drw_active'] = bool(criterion.reweight)
        history.append(record)
        print(f'seed-{seed} {loss_name:15s} ep {epoch:2d}/{max_epochs} '
              f'loss={train_loss:.4f} warm_F1={val_metrics["F1"]*100:.2f}% '
              f'warm_Acc={val_metrics["Accuracy"]*100:.2f}% ({elapsed:.1f}s)', flush=True)

        if best_val is None or (val_metrics['F1'], -val_metrics['loss']) > (best_val['F1'], -best_val['loss']):
            best_epoch, best_val = epoch, val_metrics
            pending = best_path.with_suffix('.tmp')
            torch.save(dict(
                model_args=model_args,
                state_dict=model.state_dict(),
                epoch=best_epoch,
                class_ids=list(range(1, NUM_RELATIONS + 1)),
            ), pending)
            pending.replace(best_path)

        scheduler.step()
        if not args.smoke_test:
            pending_last = last_path.with_suffix('.tmp')
            torch.save(dict(
                inner_split_sha256=audit['row_index_sha256']['inner_train'],
                loss=loss_name,
                history=history,
                best_epoch=best_epoch,
                best_val=best_val,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
            ), pending_last)
            pending_last.replace(last_path)

        if not args.smoke_test and epoch >= earliest_stop and epoch - best_epoch >= args.patience:
            break

    with (arm_dir / 'history.jsonl').open('w', encoding='utf-8') as f:
        for r in history:
            f.write(json.dumps(r, allow_nan=False) + '\n')

    # Reload best checkpoint and score inner_warm_val and genuine cold inner_cold_val
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)['state_dict'])
    warm_metrics, warm_p, warm_y = evaluate_split(model, collate, inner_warm, args.eval_batch_size, executor, device, max_steps=eval_steps)
    cold_metrics, cold_p, cold_y = evaluate_split(model, collate, inner_cold, args.eval_batch_size, executor, device, max_steps=eval_steps)

    if not args.smoke_test:
        np.testing.assert_array_equal(warm_y, inner_warm.Y.to_numpy())
        np.testing.assert_array_equal(cold_y, inner_cold.Y.to_numpy())
        for fname, frame, p, y in (
            ('inner-warm-scores.npz', inner_warm, warm_p, warm_y),
            ('inner-cold-val-scores.npz', inner_cold, cold_p, cold_y),
        ):
            pending = arm_dir / f'{fname}.tmp.npz'
            np.savez_compressed(pending, row=frame.index.to_numpy(), y=y, p=p)
            pending.replace(arm_dir / fname)
        write_json(arm_dir / 'frequency-recall.json', dict(
            inner_warm_val=frequency_recall(warm_p, warm_y, counts),
            inner_cold_val=frequency_recall(cold_p, cold_y, counts),
        ))

    result = dict(
        seed=int(seed),
        loss=loss_name,
        best_epoch=int(best_epoch),
        actual_epochs=len(history),
        total_seconds=float(sum(r['seconds'] for r in history)),
        inner_warm_val=warm_metrics,
        inner_cold_val=cold_metrics,
    )
    write_json(arm_dir / 'metrics.json', result)
    print(f'[DONE] seed-{seed} {loss_name:15s} best_ep={best_epoch} '
          f'inner_warm_Acc={warm_metrics["Accuracy"]*100:.2f}% '
          f'inner_cold_F1={cold_metrics["F1"]*100:.2f}% '
          f'inner_cold_AP={cold_metrics["AUPR"]*100:.2f}% '
          f'inner_cold_Acc={cold_metrics["Accuracy"]*100:.2f}% '
          f'({result["total_seconds"]/60:.1f} min)', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--losses', choices=LOSSES, nargs='+', default=list(LOSSES))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--drw-start-epoch', type=int, default=19)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--eval-batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')

    sys.path.insert(0, str(SA_DDI))
    sys.path.insert(0, str(HERE))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    tab = SA_DDI / 'data/drugbank.tab'
    rows, _, _ = load_drug_type_data(tab, SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    collate = CollateDrugPairs(*load_graphs(GRAPH_CACHE, set(rows.ID1) | set(rows.ID2)))

    out = args.out.resolve()
    if args.smoke_test:
        out = out.parent / 'inner-backbones-smoke'
    out.mkdir(parents=True, exist_ok=True)

    summary = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        for seed in args.seeds:
            parts, source_audit = split_single_cold_drug_types(rows, seed)
            outer_audit = audit_split(parts, source_audit)
            lock_path = frozen_split_path(seed)
            if outer_audit != read_json(lock_path):
                raise ValueError(f'Seed {seed} outer split differs from frozen archive')
            train, warm_val, test = parts
            inner_train, inner_warm, inner_cold, inner_audit = make_inner_split(train, warm_val, test, seed)
            inner_audit['outer_split_lock'] = fingerprint(lock_path)
            summary[str(seed)] = {}
            for loss_name in args.losses:
                arm_dir = out / f'seed-{seed}' / loss_name
                res = train_arm(
                    seed, loss_name, (inner_train, inner_warm, inner_cold, test),
                    inner_audit, collate, arm_dir, args, executor,
                )
                summary[str(seed)][loss_name] = res
    write_json(out / 'summary.json', dict(seeds=args.seeds, losses=args.losses, results=summary))
    print(f'Wrote {out / "summary.json"}', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()

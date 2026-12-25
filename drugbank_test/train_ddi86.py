import argparse
import os
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Data

from models import HDN_DDI
from pair_batch import CollateDrugPairs


ROOT = Path(__file__).resolve().parent
SA_DDI = Path(os.environ.get('SA_DDI_DIR', ROOT.parent / 'external' / 'SA-DDI' / 'drugbank'))
GRAPH_CACHE = ROOT / 'DrugBank' / 'id_data_dict_dsn_full_connect.pkl'
GRAPH_BLOB = '52cf354ab7ba8dcc8a3b5268cccee20a64c27e64'
NUM_RELATIONS = 86
TRAINING_LOSSES = ('ce', 'focal', 'class-balanced', 'balanced-softmax', 'tfl', 'effective-focal',
                   'logit-adjusted', 'ldam', 'ldam-drw')
MARGIN_LOSSES = ('ldam', 'ldam-drw')
LOSS_SMOKE_CHECKS = ('balanced-softmax', 'logit-adjusted', *MARGIN_LOSSES)


def parse_args():
    parser = argparse.ArgumentParser(description='Train HDN-DDI on the SA-DDI 86-class single-drug cold split.')
    parser.add_argument('--sa-ddi-dir', type=Path, default=SA_DDI)
    parser.add_argument('--graphs', type=Path, default=GRAPH_CACHE)
    parser.add_argument('--output-dir', type=Path, default=ROOT.parent / 'save' / 'ddi86' / 'single-cold')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--training-loss', choices=TRAINING_LOSSES, default='ce')
    parser.add_argument('--tfl-tail', choices=('cumulative', 'quartile'), default='cumulative',
                        help='TFL paper rule or sensitivity using the bottom training-frequency quartile.')
    parser.add_argument('--la-tau', type=float, default=.5, help='Training log-prior adjustment strength.')
    parser.add_argument('--ldam-max-m', type=float, default=5., help='Largest LDAM margin in native logit units.')
    parser.add_argument('--ldam-s', type=float, default=1., help='LDAM multiplier after subtracting the margin.')
    parser.add_argument('--drw-start-epoch', type=int, default=7, help='First one-indexed epoch with LDAM weights.')
    parser.add_argument('--drw-beta', type=float, default=.99, help='Effective-number beta for deferred weighting.')
    parser.add_argument('--save-scores', action='store_true', help='Save row-aligned validation and test probabilities.')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true', help='Verify the split and save its audit without training.')
    mode.add_argument('--smoke-test', action='store_true', help='Train at most eight batches and evaluate one row per class.')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.lr <= 0 or args.weight_decay < 0:
        parser.error('epochs, patience, batch size and lr must be positive, and weight decay nonnegative.')
    if any(not math.isfinite(value) or value <= 0 for value in (args.la_tau, args.ldam_max_m, args.ldam_s)):
        parser.error('la-tau, ldam-max-m and ldam-s must be finite and positive.')
    if args.drw_start_epoch < 1 or not 0 < args.drw_beta < 1:
        parser.error('drw-start-epoch must be positive and drw-beta must be between zero and one.')
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error('seeds must be distinct integers between 0 and 2**32 - 1.')
    args.sa_ddi_dir = args.sa_ddi_dir.resolve()
    if not (args.sa_ddi_dir / 'dataset.py').is_file():
        parser.error(f'SA-DDI source is missing at {args.sa_ddi_dir}. Set --sa-ddi-dir to its drugbank directory.')
    if not args.audit_only:
        args.graphs = args.graphs.resolve()
        if not args.graphs.is_file():
            parser.error(f'HDN-DDI graph cache is missing: {args.graphs}')
        if args.device == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA was requested but is unavailable in this environment.')
        if args.device == 'auto':
            args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.smoke_test:
        args.epochs = 1
        args.seeds = args.seeds[:1]
    return args


def load_graphs(path, drug_ids):
    payload = path.read_bytes()
    if path == GRAPH_CACHE:
        blob = hashlib.sha1(f'blob {len(payload)}\0'.encode() + payload).hexdigest()
        if blob != GRAPH_BLOB:
            raise ValueError(f'Official graph cache is incomplete or differs from Git blob {GRAPH_BLOB}.')
    cache = pickle.loads(payload)
    missing = drug_ids - cache.keys()
    if missing:
        raise ValueError(f'HDN-DDI graph cache lacks {len(missing)} SA-DDI drugs, e.g. {sorted(missing)[:5]}.')
    graphs, substructures = {}, {}
    for drug in sorted(drug_ids):
        graph = cache[drug][1]
        if graph.y.eq(2).sum().item() != 1:
            raise ValueError(f'Expected one molecular node in the graph for {drug}.')
        substructures[drug] = tuple(graph.y.eq(1).nonzero(as_tuple=True)[0].tolist())
        if not substructures[drug]:
            raise ValueError(f'No substructure nodes in the graph for {drug}.')
        graphs[drug] = Data(x=graph.x.float(), edge_index=graph.edge_index.long(), y=graph.y)
    return graphs, substructures


def make_loader(rows, collate, batch_size, seed=None):
    records = list(rows[['ID1', 'ID2', 'Y']].itertuples(index=False, name=None))
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return torch.utils.data.DataLoader(
        records, batch_size=batch_size, shuffle=seed is not None, generator=generator, collate_fn=collate,
    )


def run_batches(model, loader, criterion, device, optimizer=None, max_steps=None, *, prediction_transform=None,
                check_gradients=False):
    training = optimizer is not None
    model.train(training)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    sample_count = 0
    probabilities, targets = [], []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for step, (head, tail, cross, labels) in enumerate(loader, start=1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model.classify(*(graph.to(device, non_blocking=True) for graph in (head, tail, cross)))
            loss = criterion(logits, labels.to(device, non_blocking=True))
            if training:
                loss.backward()
                if check_gradients:
                    grad = torch.linalg.vector_norm(model.KGE.rel_emb.weight.grad).item()
                    if not math.isfinite(loss.item()) or not math.isfinite(grad) or not 0 < grad < 1e3:
                        raise ValueError(f'Invalid smoke loss {loss.item()} or relation-head gradient norm {grad}')
                optimizer.step()
            else:
                probabilities.append(logits.softmax(dim=1) if prediction_transform is None else prediction_transform(logits))
                targets.append(labels.numpy())
            loss_sum.add_(loss.detach(), alpha=len(labels))
            sample_count += len(labels)
            if step == max_steps:
                break
    loss = loss_sum.item() / sample_count
    if training:
        return loss, None, None
    return loss, torch.cat(probabilities).cpu().numpy(), np.concatenate(targets)


def evaluate(model, loader, criterion, device, compute_metrics):
    loss, probabilities, targets = run_batches(model, loader, criterion, device)
    return {'loss': loss, **compute_metrics(probabilities, targets)}


class LDAMLoss(torch.nn.Module):
    def __init__(self, margins, scale, weight=None, start_epoch=None):
        super().__init__()
        self.register_buffer('margins', margins)
        self.register_buffer('weight', weight)
        self.scale = scale
        self.start_epoch = start_epoch
        self.reweight = False

    def set_epoch(self, epoch):
        self.reweight = self.start_epoch is not None and epoch >= self.start_epoch

    def forward(self, logits, y):
        adjusted = logits.scatter_add(1, y[:, None], -self.margins[y, None].to(logits.dtype))
        loss = F.cross_entropy(self.scale * adjusted, y, reduction='none')
        if self.reweight:
            loss = loss * self.weight[y]
        return loss.mean()


def effective_number_weights(counts, beta):
    weights = (1 - beta) / -np.expm1(counts * np.log(beta))
    normalizer = float(np.average(weights, weights=counts))
    return weights / normalizer, normalizer


def training_objective(name, counts, device, tfl_tail='cumulative', *, la_tau=.5, ldam_max_m=5., ldam_s=1.,
                       drw_start_epoch=7, drw_beta=.99):
    """Build the training loss from this split's class counts only."""
    if name == 'ce':
        return torch.nn.CrossEntropyLoss(), {}
    if (name in ('balanced-softmax', 'class-balanced', 'effective-focal', 'logit-adjusted', *MARGIN_LOSSES)
            and np.any(counts <= 0)):
        raise ValueError(f'{name} requires positive training support for every class')
    if name == 'balanced-softmax':
        prior = torch.as_tensor(counts, dtype=torch.float32, device=device).log()
        return lambda logits, y: F.cross_entropy(logits + prior, y), {'log_counts': prior.tolist()}
    if name == 'logit-adjusted':
        if not math.isfinite(la_tau) or la_tau <= 0:
            raise ValueError('Logit adjustment requires finite positive tau')
        prior = torch.as_tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=device)
        return lambda logits, y: F.cross_entropy(logits + la_tau * prior, y), {
            'tau': la_tau, 'log_prior': prior.tolist()}
    if name in MARGIN_LOSSES:
        if any(not math.isfinite(value) or value <= 0 for value in (ldam_max_m, ldam_s)):
            raise ValueError('LDAM requires finite positive max_m and s')
        margins = 1. / counts.astype(float)**.25
        margins *= ldam_max_m / margins.max()
        metadata = dict(max_m=ldam_max_m, s=ldam_s, margins=margins.tolist())
        weight, start = None, None
        if name == 'ldam-drw':
            if drw_start_epoch < 1 or not 0 < drw_beta < 1:
                raise ValueError('Invalid deferred reweighting start epoch or beta')
            weights, normalizer = effective_number_weights(counts, drw_beta)
            metadata.update(drw_start_epoch=drw_start_epoch, drw_beta=drw_beta, class_weights=weights.tolist(),
                            weight_normalizer=normalizer, reduction='mean of sample-weighted losses')
            weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
            start = drw_start_epoch
        return LDAMLoss(torch.as_tensor(margins, dtype=torch.float32, device=device), ldam_s, weight, start), metadata
    weight = None
    metadata = {}
    if name in ('class-balanced', 'effective-focal'):
        # Tail-Aware Focal Loss (btag413, Eqs. 1–3) uses beta = 0.99.
        beta = .99 if name == 'effective-focal' else .9999
        weights, normalizer = effective_number_weights(counts, beta)
        weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
        metadata = {'beta': beta}
    if name == 'class-balanced':
        return lambda logits, y: (F.cross_entropy(logits, y, reduction='none') * weight[y]).mean(), metadata

    gamma, tail_bonus, threshold = 2, 2, .9
    # TFMD Eq. 6 uses cumulative training record mass in descending class-frequency order.
    metadata['gamma'] = gamma
    if name == 'effective-focal':
        metadata.update(weight_normalizer=normalizer, class_weights=weights.tolist())
    if name == 'tfl':
        if tfl_tail == 'quartile':
            cutoff = float(np.quantile(counts, .25))
            tail_ids = np.flatnonzero(counts <= cutoff)
        else:
            cutoff = threshold
            order = np.argsort(-counts, kind='stable')
            tail_ids = order[np.cumsum(counts[order]) > threshold * counts.sum()]
        is_tail = torch.as_tensor(np.isin(np.arange(len(counts)), tail_ids), device=device)
        metadata.update(beta=tail_bonus, tail_rule=tfl_tail, cutoff=cutoff,
                        tail_type_ids=sorted((tail_ids + 1).tolist()))

    def focal(logits, y):
        nll = F.cross_entropy(logits, y, reduction='none')
        factor = (-torch.expm1(-nll)).pow(gamma)
        if name == 'tfl':
            factor = factor + tail_bonus * is_tail[y]
        if name == 'effective-focal':
            factor = factor * weight[y]
        return (factor * nll).mean()

    return focal, metadata


def smoke_objective(name, criterion, metadata, counts, device):
    """Check loss and gradient against an independent expression at HDN logit scale."""
    ids = np.argsort(counts)[[0, len(counts)//2, -1]]
    y = torch.as_tensor(ids, device=device)
    logits = torch.linspace(-23.4, 34.75, len(ids)*len(counts), device=device).reshape(len(ids), -1)
    logits.requires_grad_()
    if name in MARGIN_LOSSES:
        shifts = torch.as_tensor(metadata['margins'], device=device)[y]
        adjusted = (logits - F.one_hot(y, len(counts)) * shifts[:, None]) * metadata['s']
        reference = F.cross_entropy(adjusted, y, reduction='none')
    else:
        offsets = metadata['log_counts'] if name == 'balanced-softmax' else metadata['log_prior']
        tau = metadata.get('tau', 1.)
        reference = F.cross_entropy(logits + tau * torch.as_tensor(offsets, device=device), y, reduction='none')
    phases = [(1, reference.mean())]
    if name == 'ldam-drw':
        start = metadata['drw_start_epoch']
        weights = torch.as_tensor(metadata['class_weights'], device=device)
        phases = [(start-1, reference.mean()), (start, (reference * weights[y]).mean())]
    for epoch, expected in phases:
        if isinstance(criterion, LDAMLoss):
            criterion.set_epoch(epoch)
        loss = criterion(logits, y)
        actual_grad, = torch.autograd.grad(loss, logits)
        expected_grad, = torch.autograd.grad(expected, logits, retain_graph=True)
        torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-6, atol=1e-7)
        norm = float(torch.linalg.vector_norm(actual_grad))
        if not math.isfinite(norm) or not 0 < norm < 1e3:
            raise ValueError(f'{name} smoke loss has invalid logit gradient {norm}')
        print(f'{name} analytical smoke epoch {epoch}, loss {loss.item():.6f}, gradient norm {norm:.6f}', flush=True)


def frequency_recall(probabilities, targets, counts):
    low, high = np.quantile(counts, (.25, .75))
    correct = targets == probabilities.argmax(axis=1)
    support = np.bincount(targets, minlength=len(counts))
    hits = np.bincount(targets[correct], minlength=len(counts))
    groups = {'tail': counts <= low, 'middle': (counts > low) & (counts < high),
              'head': (counts > low) & (counts >= high)}
    result = {}
    for group, mask in groups.items():
        covered = mask & (support > 0)
        result[group] = {'classes': int(covered.sum()), 'rows': int(support[covered].sum()),
                         'macro_recall': float(np.mean(hits[covered] / support[covered])) if covered.any() else None}
    return result


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def audit_split(splits, source_audit):
    train, validation, test = splits
    known = set(train['ID1']) | set(train['ID2'])
    novel = set(source_audit['held_out_drug_ids'])
    if (known & novel or not validation[['ID1', 'ID2']].isin(known).all().all()
            or not (test['ID1'].isin(known) ^ test['ID2'].isin(known)).all()
            or not (test['ID1'].isin(novel) ^ test['ID2'].isin(novel)).all()):
        raise ValueError('The SA-DDI split does not satisfy single-drug cold-start constraints.')
    return {
        **source_audit,
        'split_sizes': dict(zip(('train', 'validation', 'test'), map(len, splits))),
        'row_index_sha256': {
            name: hashlib.sha256(split.index.to_numpy(dtype='<i8').tobytes()).hexdigest()
            for name, split in zip(('train', 'validation', 'test'), splits)
        },
    }


def train_seed(args, seed, splits, collate, seed_dir, compute_metrics):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train, validation, test = splits
    if args.smoke_test:
        validation, test = validation.drop_duplicates('Y'), test.drop_duplicates('Y')
    train_loader = make_loader(train, collate, args.batch_size, seed)
    val_loader = make_loader(validation, collate, args.evaluation_batch_size)
    test_loader = make_loader(test, collate, args.evaluation_batch_size)
    model_args = {
        'in_features': collate.features.shape[1],
        'hidd_dim': 128, 'kge_dim': 128, 'rel_total': NUM_RELATIONS,
        'heads_out_feat_params': [64] * 6, 'blocks_params': [2] * 6,
        # PyG adds self-loops by shared batch index, which can connect unrelated pairs.
        'inter_self_loops': False, 'reuse_self_loops': True,
    }
    model = HDN_DDI(**model_args).to(args.device)
    eval_criterion = torch.nn.CrossEntropyLoss()
    counts = np.bincount(train.Y, minlength=NUM_RELATIONS)
    criterion, loss_metadata = training_objective(
        args.training_loss, counts, args.device, args.tfl_tail,
        la_tau=getattr(args, 'la_tau', .5), ldam_max_m=getattr(args, 'ldam_max_m', 5.),
        ldam_s=getattr(args, 'ldam_s', 1.), drw_start_epoch=getattr(args, 'drw_start_epoch', 7),
        drw_beta=getattr(args, 'drw_beta', .99),
    )
    earliest_patience_stop = 1
    if args.training_loss == 'ldam-drw':
        earliest_patience_stop = loss_metadata['drw_start_epoch'] + args.patience - 1
        loss_metadata['early_stopping'] = dict(
            patience=args.patience, earliest_patience_stop_epoch=earliest_patience_stop,
            rule='Apply the original validation patience after the first patience-length DRW window.',
        )
    smoke_check = args.smoke_test and args.training_loss in LOSS_SMOKE_CHECKS
    if smoke_check:
        smoke_objective(args.training_loss, criterion, loss_metadata, counts, args.device)
    if args.training_loss != 'ce' or args.save_scores:
        write_json(seed_dir/'training-loss.json', dict(name=args.training_loss, class_counts=counts.tolist(),
                                                      parameters=loss_metadata, validation_loss='ce'))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.96)
    checkpoint = seed_dir / 'best.pt'
    best_epoch, best_val = None, None
    with (seed_dir / 'history.jsonl').open('w', encoding='utf-8') as history:
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            if isinstance(criterion, LDAMLoss):
                criterion.set_epoch(epoch)
            train_loss, _, _ = run_batches(
                model, train_loader, criterion, args.device, optimizer, 8 if args.smoke_test else None,
                check_gradients=smoke_check,
            )
            val = evaluate(model, val_loader, eval_criterion, args.device, compute_metrics)
            record = {'epoch': epoch, 'train_loss': train_loss, 'seconds': perf_counter() - start, 'validation': val}
            if args.training_loss == 'ldam-drw':
                record['drw_active'] = criterion.reweight
            print(json.dumps(record, allow_nan=False), file=history, flush=True)
            print(f'Seed {seed} epoch {epoch}/{args.epochs} {json.dumps(record)}', flush=True)
            if best_val is None or (val['F1'], -val['loss']) > (best_val['F1'], -best_val['loss']):
                best_epoch, best_val = epoch, val
                pending = checkpoint.with_suffix('.tmp')
                torch.save({
                    'model_args': model_args, 'state_dict': model.state_dict(), 'epoch': best_epoch,
                    'class_ids': list(range(1, NUM_RELATIONS + 1)),
                }, pending)
                pending.replace(checkpoint)
            if epoch >= earliest_patience_stop and epoch - best_epoch >= args.patience:
                break
            scheduler.step()
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True)['state_dict'])
    test_loss, probabilities, targets = run_batches(model, test_loader, eval_criterion, args.device)
    scores = {'loss': test_loss, **compute_metrics(probabilities, targets)}
    if args.save_scores:
        split_recall = {}
        for name, rows, p, y in [('test', test, probabilities, targets),
                                 ('validation', validation, *run_batches(model, val_loader, eval_criterion, args.device)[1:])]:
            np.testing.assert_array_equal(y, rows.Y)
            np.savez_compressed(seed_dir/f'{name}-scores.npz', row=rows.index.to_numpy(), y=y, p=p)
            split_recall[name] = frequency_recall(p, y, counts)
        write_json(seed_dir/'frequency-recall.json', split_recall)
    result = {
        'seed': seed, 'best_epoch': best_epoch, 'validation': best_val, 'test': scores,
        'actual_epochs': epoch,
        'evaluated_rows': {'validation': len(validation), 'test': len(test)},
    }
    write_json(seed_dir / 'metrics.json', result)
    print(f'Seed {seed} test {json.dumps(scores)}', flush=True)
    return result


def main():
    args = parse_args()
    args.evaluation_batch_size = args.batch_size
    if args.device == 'cuda' and args.batch_size < 512:
        args.evaluation_batch_size = min(4 * args.batch_size, 512)
    sys.path.insert(0, str(args.sa_ddi_dir))
    sys.path.insert(0, str(ROOT))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    from metrics import compute_type_metrics

    rows, _, skipped = load_drug_type_data(
        args.sa_ddi_dir / 'data/drugbank.tab', args.sa_ddi_dir / 'data/preprocessed/drugbank/drug_data.pkl',
    )
    prefix = 'audit-' if args.audit_only else 'smoke-' if args.smoke_test else 'run-'
    run_dir = args.output_dir / f'{prefix}{uuid4().hex[:12]}'
    run_dir.mkdir(parents=True)
    print(f'Output {run_dir}', flush=True)
    write_json(run_dir / 'config.json', {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'usable_rows': len(rows), 'skipped_rows': skipped,
        'split_source_sha256': hashlib.sha256((args.sa_ddi_dir / 'dataset.py').read_bytes()).hexdigest(),
    })
    if not args.audit_only:
        collate = CollateDrugPairs(*load_graphs(args.graphs, set(rows['ID1']) | set(rows['ID2'])))
        print(f'Device {args.device}, hierarchical graphs {len(collate.drug_indices)}', flush=True)
    results = []
    for seed in args.seeds:
        seed_dir = run_dir / f'seed-{seed}'
        seed_dir.mkdir()
        splits, source_audit = split_single_cold_drug_types(rows, seed)
        audit = audit_split(splits, source_audit)
        write_json(seed_dir / 'split.json', audit)
        print(f"Seed {seed} split {audit['split_sizes']}, held-out drugs {len(audit['held_out_drug_ids'])}", flush=True)
        if not args.audit_only:
            results.append(train_seed(args, seed, splits, collate, seed_dir, compute_type_metrics))
    if results:
        summary = {}
        for metric in ('F1', 'AUC', 'AUPR', 'Accuracy', 'Precision'):
            values = [run['test'][metric] for run in results]
            summary[metric] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
        write_json(run_dir / 'summary.json', {'smoke_test': args.smoke_test, 'runs': results, 'test': summary})


if __name__ == '__main__':
    main()

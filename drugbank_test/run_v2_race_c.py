"""Iteration V2 cold-start objective race on the checked seed-42 fast protocol."""
import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import _project
import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from models import normalize_graph
from run_v2_existence_probes import class_groups, data, profiles, read, row_groups, sha, write
from run_v2_race_b import (
    BASELINE_PARAMS, FAST_BUDGET, FAST_OUTPUT, MODEL_ARGS, SUMMARY_NAMES, IndexedRows,
    atomic_checkpoint, history_line, joint_classify, locked_split, make_optimizer, prefetch,
    require_finite, run_batches, say, set_seed, slice_score, validation_due, write_scores,
)
from train_ddi86 import HDN_DDI, make_loader

SEED = 42
ARMS = ('c1', 'c2', 'c3', 'c4', 'c5')
OUTPUT = FAST_OUTPUT.with_name('race_c_fast')
ANCHOR = FAST_OUTPUT / 'baseline' / f'seed-{SEED}'
ANCHOR_SPLIT = '41fa7cca132ac236027d38e60cbab5d5755c2cf77b25040e5fe9bd5c36f3b779'
ALPHA = .20
PRIOR_TAU = .25
MARGIN = .25
BETA = 1.
AUX_WEIGHT = .10
FINETUNE_WEIGHT = .05
CLASSES = 86
SLICES = ('All', 'Head', 'Middle', 'Tail', 'G1', 'G2', 'G3', 'Head-cold', 'Tail-cold')
DETAILS = {
    'c1': 'Class-conditional clipped inverse product of role-drug event multiplicities.',
    'c2': 'Training-only log prior from geometric mean of role-effective drug counts.',
    'c3': 'Averaged softplus margin against distinct train-derived role-dominant events.',
    'c4': 'True-event forward/reverse margin on a single shared stochastic encoding.',
    'c5': 'Baseline-initialized frozen encoder and decoder-only tuning with c2+c3+c4.',
}
REFERENCES = {
    'c1': 'https://proceedings.mlr.press/v306/zhao26bt.html',
    'c2': 'https://cs.nyu.edu/~mohri/pub/lid.pdf',
    'c5': 'https://papers.nips.cc/paper_files/paper/2025/hash/080f4f177c727627d0a8648c29d0802d-Abstract-Conference.html',
}


class TrainStatistics:
    """Every fitted statistic is derived exclusively from outer-train rows."""

    def __init__(self, train):
        self.drugs, counts = profiles(train)
        self.indices = {drug: i for i, drug in enumerate(self.drugs)}
        self.counts = counts[:, :2]
        y = train.Y.to_numpy(dtype=np.int64)
        h = train.ID1.map(self.indices).to_numpy(dtype=np.int64)
        t = train.ID2.map(self.indices).to_numpy(dtype=np.int64)
        event_count = np.bincount(y, minlength=CLASSES)
        if not (event_count > 0).all():
            raise ValueError('Expected all 86 classes in outer train')
        role_count = np.column_stack((self.counts[h, 0, y], self.counts[t, 1, y]))
        if not (role_count > 0).all():
            raise ValueError('A training row has zero same-role profile support')

        w = np.exp(-ALPHA * np.log(role_count).sum(1))
        for clip in (True, False):
            w /= (np.bincount(y, weights=w, minlength=CLASSES) / event_count)[y]
            if clip:
                w = np.clip(w, .5, 2.)
        np.testing.assert_allclose(np.bincount(y, weights=w) / event_count, 1., atol=1e-12, rtol=0)
        effective = self.counts.sum(axis=0).astype(np.float64)**2 / (self.counts**2).sum(axis=0)
        shared = np.sqrt(effective[0] * effective[1])
        offset = PRIOR_TAU * np.log(shared / shared.sum())

        dominant = self.counts.argmax(axis=2)
        competitors = np.column_stack((dominant[h, 0], dominant[t, 1]))
        active = competitors != y[:, None]
        active[:, 1] &= competitors[:, 0] != competitors[:, 1]
        observed = set(train[['ID1', 'ID2', 'Y']].itertuples(index=False, name=None))
        reverse_same = np.array([(v, u, c) in observed for u, v, c in
                                 train[['ID1', 'ID2', 'Y']].itertuples(index=False, name=None)])
        self.weights = torch.as_tensor(w, dtype=torch.float32, device='cuda')
        self.offset = torch.as_tensor(offset, dtype=torch.float32, device='cuda')
        self.competitors = torch.as_tensor(competitors, dtype=torch.long, device='cuda')
        self.active = torch.as_tensor(active, dtype=torch.bool, device='cuda')
        self.antisym_active = torch.as_tensor(~reverse_same, dtype=torch.bool, device='cuda')
        self.meta = dict(source='outer train only', rows=len(train),
                         row_index_sha256=hashlib.sha256(train.index.to_numpy(dtype='<i8').tobytes()).hexdigest(),
                         alpha=ALPHA, clip_before_final_class_mean=[.5, 2.], weights_min=float(w.min()),
                         weights_max=float(w.max()), weights_mean=float(w.mean()),
                         effective_head=effective[0].tolist(), effective_tail=effective[1].tolist(),
                         effective_prior=(shared / shared.sum()).tolist(), offset=offset.tolist(),
                         competitors_per_row=dict(zip(('zero', 'one', 'two'),
                                                      np.bincount(active.sum(1), minlength=3).tolist())),
                         dominant_tie_break='smallest class index', prior_tau=PRIOR_TAU,
                         train_reverse_same_event_rows=int(reverse_same.sum()))

    def partner_candidates(self, frame):
        index = frame.partner.map(self.indices).to_numpy(dtype=np.int64)
        partner_role = frame.cold_role.eq('head').to_numpy(dtype=np.int64)
        counts = self.counts[index, partner_role]
        return counts.argmax(1), counts.sum(1) > 0


class TrainRows(IndexedRows):
    def batch(self, index):
        return (*super().batch(index), index.pin_memory())


def c2_fp_statistics(train):
    """Smooth the role-effective coverage and reduce its training-only log offset."""
    stats = TrainStatistics(train)
    shared = np.sqrt(np.asarray(stats.meta['effective_head']) * stats.meta['effective_tail'])
    smoothed = shared + 5.
    offset = .18 * np.log(smoothed / smoothed.sum())
    stats.meta.update(original_c2_offset=stats.meta['offset'], prior_tau=.18, coverage_smoothing=5.,
                      effective_prior=(smoothed / smoothed.sum()).tolist(), offset=offset.tolist(),
                      offset_span=float(np.ptp(offset)))
    stats.offset = torch.as_tensor(offset, dtype=torch.float32, device='cuda')
    return stats


def baseline_lock(splits, split_path, digest):
    config, metrics = read(ANCHOR / 'config.json'), read(ANCHOR / 'metrics.json')
    if (digest != ANCHOR_SPLIT or sha(ANCHOR / 'split.json') != digest or sha(split_path) != digest
            or config['split_sha256'] != digest or config['model_args'] != MODEL_ARGS
            or config['parameters'] != BASELINE_PARAMS or config['seed'] != SEED
            or config['protocol'] != 'fast' or config['optimizer'] != 'torch.optim.Adam(fused=True)'
            or config['train_local_ops'] != 'disjoint graph union' or config['dtype'] != 'float32'
            or config['train_autocast'] != 'bfloat16'
            or any(config[key] != value for key, value in FAST_BUDGET.items())
            or config['validation_epochs'] != [i for i in range(1, 31) if validation_due(i, True)]):
        raise ValueError('baseline_fast protocol or split mismatch')
    np.testing.assert_allclose([metrics['test']['F1'], metrics['test']['AUPR']],
                               [0.6606318551926343, 0.703315968975656], rtol=0, atol=1e-12)
    original_sources = {name: sha(Path(__file__).with_name(name)) for name in config['implementation_sha256']}
    if 'core_sha256' in config and config['core_sha256'] != _project.core_hashes():
        raise ValueError('SPARC-DDI core differs from the baseline run')
    if original_sources != config['implementation_sha256']:
        raise ValueError('A baseline source has changed since the archived fast run')
    for name, frame in zip(('validation', 'test'), splits[1:]):
        with np.load(ANCHOR / f'{name}-scores.npz', allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['row'], frame.index)
            np.testing.assert_array_equal(archive['y'], frame.Y)
            for field in ('logits', 'p'):
                if archive[field].shape != (len(frame), CLASSES) or archive[field].dtype != np.float32:
                    raise ValueError(f'Unexpected baseline score shape or dtype for {name}')
    files = ('config.json', 'metrics.json', 'split.json', 'best.pt', 'test-scores.npz',
             'validation-scores.npz', 'slice-metrics.json')
    return dict(folder=str(ANCHOR), split_sha256=digest,
                files_sha256={name: sha(ANCHOR / name) for name in files},
                original_sources_sha256=original_sources, metrics=metrics['test'])


def build_model(arm):
    set_seed(SEED)
    model = HDN_DDI(**MODEL_ARGS).cuda()
    if sum(p.numel() for p in model.parameters()) != BASELINE_PARAMS:
        raise ValueError('Unexpected HDN parameter count')
    if arm in ('c5', 'baseline'):
        loaded = torch.load(ANCHOR / 'best.pt', map_location='cpu', weights_only=True)
        if (loaded['arm'] != 'baseline' or loaded['epoch'] != read(ANCHOR / 'metrics.json')['best_epoch']
                or loaded['model_args'] != MODEL_ARGS or loaded['class_ids'] != list(range(1, 87))):
            raise ValueError('Unexpected baseline checkpoint')
        model.load_state_dict(loaded['state_dict'], strict=True)
    if arm == 'c5':
        model.requires_grad_(False)
        model.co_attention.requires_grad_(True)
        model.KGE.requires_grad_(True)
    return model


def joint_embeddings(model, head, tail, cross):
    """The baseline fast disjoint-union path up to its six molecular readouts."""
    num_head, batch_size = head.num_nodes, head.graph_count
    joint = Data(x=torch.cat((head.x, tail.x)), y=torch.cat((head.y, tail.y)),
                 edge_index=torch.cat((head.edge_index, tail.edge_index + num_head), dim=1),
                 batch=torch.cat((head.batch, tail.batch + batch_size)),
                 molecular_nodes=torch.cat((head.molecular_nodes, tail.molecular_nodes + num_head)),
                 graph_count=2 * batch_size, self_loops_included=True)
    model._encode_input(joint)
    sequence = []
    for block in model.blocks:
        x = joint.x
        intra = block.intraAtt(joint)
        inter_h, inter_t = block.interAtt(SimpleNamespace(x=x[:num_head]), SimpleNamespace(x=x[num_head:]), cross)
        message = torch.cat((intra, torch.cat((inter_h, inter_t))), dim=1)
        pooled_input = F.elu(normalize_graph(block.norm, joint, message))
        joint.x = block.pool(pooled_input, joint.edge_index)
        sequence.append(joint.x.index_select(0, joint.molecular_nodes))
    sequence = torch.stack(sequence, dim=1)
    return sequence[:batch_size], sequence[batch_size:]


def decode(model, head, tail):
    return model.KGE.score_all(head, tail, model.co_attention(head, tail))


def objective(arm, model, stats, index, target, graphs=None, features=None):
    reverse = None
    if arm in ('c4', 'c5'):
        h, t = joint_embeddings(model, *graphs) if features is None else features
        logits = decode(model, h, t)
        reverse = decode(model, t, h)
    else:
        logits = joint_classify(model, *graphs)
    logits32 = logits.float()
    ce_input = logits32 + stats.offset if arm in ('c2', 'c2_fp', 'c5') else logits32
    losses = F.cross_entropy(ce_input, target, reduction='none')
    if arm == 'c1':
        losses = losses * stats.weights[index]
    ce = losses.mean()
    parts = {'ce': ce}
    total = ce
    weight = FINETUNE_WEIGHT if arm == 'c5' else AUX_WEIGHT
    if arm in ('c3', 'c4', 'c5'):
        truth = logits32.gather(1, target[:, None])
    if arm in ('c3', 'c5'):
        negative = logits32.gather(1, stats.competitors[index])
        active = stats.active[index]
        penalty = F.softplus(BETA * (negative - truth + MARGIN)) * active
        shortcut = (penalty.sum(1) / active.sum(1).clamp_min(1)).mean()
        parts['weighted_shortcut'] = weight * shortcut
        total = total + parts['weighted_shortcut']
    if reverse is not None:
        reverse_truth = reverse.float().gather(1, target[:, None]).squeeze(1)
        antisym = (F.softplus(BETA * (reverse_truth - truth.squeeze(1) + MARGIN))
                   * stats.antisym_active[index]).mean()
        parts['weighted_antisym'] = weight * antisym
        total = total + parts['weighted_antisym']
    return total, logits, parts


@torch.no_grad()
def check_reverse_equivariance(model, train, collate):
    sample = train.sample(n=128, random_state=SEED)
    h, t, cross, _ = next(iter(make_loader(sample, collate, len(sample))))
    h, t, cross = h.cuda(), t.cuda(), cross.cuda()
    model.eval()
    h_rep, t_rep = joint_embeddings(model, h, t, cross)
    forward = decode(model, h_rep, t_rep)
    reused = decode(model, t_rep, h_rep)
    fast = joint_classify(model, h, t, cross)
    explicit = model.classify(t.clone(), h.clone(), Data(edge_index=cross.edge_index.flip(0)))
    swapped = sample.rename(columns={'ID1': 'ID2', 'ID2': 'ID1'})
    sh, st, sc, _ = next(iter(make_loader(swapped, collate, len(sample))))
    rebuilt = model.classify(sh.cuda(), st.cuda(), sc.cuda())
    torch.testing.assert_close(forward, fast, rtol=2e-5, atol=5e-5)
    torch.testing.assert_close(reused, explicit, rtol=2e-5, atol=5e-5)
    torch.testing.assert_close(reused, rebuilt, rtol=2e-5, atol=5e-5)
    return dict(rows=len(sample), dtype='float32', joint_forward_max_abs=(forward-fast).abs().max().item(),
                flipped_reverse_max_abs=(reused-explicit).abs().max().item(),
                rebuilt_reverse_max_abs=(reused-rebuilt).abs().max().item(),
                reverse_top1_agreement=(reused.argmax(1) == rebuilt.argmax(1)).float().mean().item(),
                training_reverse='reuse one sampled pair of encoder representations; separate train-mode passes would resample dropout')


def smoke_all(train, collate, stats, lock):
    sample_offsets = np.random.default_rng(SEED).choice(len(train), size=256, replace=False)
    indexed = TrainRows(train, collate)
    packed = indexed.batch(torch.as_tensor(sample_offsets))
    train_id = stats.meta['row_index_sha256']
    if train_id != lock['original_row_hash']:
        raise ValueError('Objective source is not the exact archived outer train')
    equivalence = check_reverse_equivariance(build_model('baseline'), train, collate)
    say('reverse-equivalence ' + json.dumps(equivalence))
    for arm in ARMS:
        model = build_model(arm)
        model.train(arm != 'c5')
        optimizer = make_optimizer(model, FAST_BUDGET, fast=True)
        h, t, cross, y, offsets = (v.cuda() for v in packed)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            loss, logits, parts = objective(arm, model, stats, offsets, y, graphs=(h, t, cross))
        if logits.dtype != torch.bfloat16 or loss.dtype != torch.float32:
            raise ValueError(f'{arm} failed BF16 forward / FP32 objective')
        require_finite(loss, f'{arm} smoke loss')
        if any(value.item() >= parts['ce'].item() for name, value in parts.items() if name != 'ce'):
            raise ValueError(f'{arm} auxiliary penalty should be smaller than CE at smoke initialization')
        loss.backward()
        grads = [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]
        missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None
                   and '.readout.' not in name]
        if missing:
            raise ValueError(f'{arm} parameters without a gradient {missing}')
        for name, grad in grads:
            require_finite(grad, f'{arm} smoke gradient of {name}')
        if model.KGE.rel_emb.weight.grad.norm().item() == 0:
            raise ValueError(f'{arm} smoke RESCAL gradient is zero')
        optimizer.step()
        require_finite(torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()])),
                       f'{arm} smoke parameters after optimizer')
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise ValueError('Frozen parameters have gradients')
        record = dict(arm=arm, seed=SEED, passed=True, train_samples=len(offsets), train_sha256=train_id,
                      gradients=len(grads), loss={name: value.item() for name, value in parts.items()},
                      reverse_equivariance=equivalence, bf16_logits=True, fp32_loss=True)
        output = OUTPUT / arm / f'seed-{SEED}'
        output.mkdir(parents=True, exist_ok=True)
        if not (output / 'smoke.json').exists():
            write(output / 'smoke.json', record)
        say('smoke ' + json.dumps(record, allow_nan=False))


@torch.no_grad()
def cache_embeddings(model, cohort, executor):
    model.eval()
    heads, tails, labels = [], [], []
    for h, t, cross, target, *_ in prefetch(cohort, cohort.loader(FAST_BUDGET['evaluation_batch_size']), executor):
        head, tail, _ = model.encode(h.cuda(non_blocking=True), t.cuda(non_blocking=True), cross.cuda(non_blocking=True))
        heads.append(head)
        tails.append(tail)
        labels.append(target.numpy())
    np.testing.assert_array_equal(np.concatenate(labels), cohort.y)
    return torch.cat(heads), torch.cat(tails), torch.tensor(cohort.y, device='cuda')


@torch.inference_mode()
def cache_validation(model, cache):
    head, tail, target = cache
    model.eval()
    batches = zip(head.split(512), tail.split(512), target.split(512))
    output = []
    loss_sum = torch.zeros((), device='cuda', dtype=torch.float64)
    for h, t, y in batches:
        logits = decode(model, h, t)
        output.append(logits.softmax(1))
        loss_sum.add_(F.cross_entropy(logits, y), alpha=len(y))
    return loss_sum.item() / len(target), torch.cat(output).cpu().numpy(), target.cpu().numpy(), None


def train_epoch(arm, model, indices, opt, stats, executor, train=None, cache=None):
    model.train(arm != 'c5')
    if cache is None:
        batches = ((*batch, None) for batch in prefetch(train, indices, executor))
    else:
        cache_h, cache_t, cache_y = cache

        def cached_batch():
            for idx in indices:
                idx = idx.cuda()
                yield None, None, None, cache_y[idx], idx, (cache_h[idx], cache_t[idx])

        batches = cached_batch()

    totals = torch.zeros(3, device='cuda', dtype=torch.float64)
    zero = torch.zeros((), device='cuda')
    count, steps = 0, 0
    for h, t, cross, y, idx, features in batches:
        y, idx = y.cuda(non_blocking=True), idx.cuda(non_blocking=True)
        graphs = None if features is not None else tuple(g.cuda(non_blocking=True) for g in (h, t, cross))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            loss, _, parts = objective(arm, model, stats, idx, y, graphs=graphs, features=features)
        loss.backward()
        opt.step()
        pieces = [parts.get(key, zero) for key in ('ce', 'weighted_shortcut', 'weighted_antisym')]
        totals.add_(torch.stack(pieces).detach(), alpha=len(y))
        count += len(y)
        steps += 1
    require_finite(totals, f'{arm} averaged training objective')
    require_finite(torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()])),
                   f'{arm} parameters at epoch end')
    if count != len(indices.dataset):
        raise ValueError('The training epoch must cover each outer train row exactly once')
    ce, shortcut, antisym = (totals / count).tolist()
    return dict(train_loss=ce + shortcut + antisym, train_ce=ce, weighted_shortcut=shortcut,
                weighted_antisym=antisym, train_batches=steps)


def restore_training(model, opt, scheduler, rng, out, resume):
    last_path = out / 'last.pt'
    history_path = out / 'history.jsonl'
    if not resume or not last_path.exists():
        if history_path.exists():
            raise ValueError('Training history exists without a recovery checkpoint')
        return 1, None, None, None
    last = torch.load(last_path, map_location='cpu', weights_only=True)
    model.load_state_dict(last['state_dict'], strict=True)
    opt.load_state_dict(last['optimizer'])
    scheduler.load_state_dict(last['scheduler'])
    rng.set_state(last['sampler_rng'])
    torch.set_rng_state(last['cpu_rng'])
    torch.cuda.set_rng_state(last['cuda_rng'])
    best = last['best']
    if best is not None:
        atomic_checkpoint(out / 'best.pt', best)
    epoch = last['record']['epoch']
    prior = [json.loads(line) for line in history_path.read_text(encoding='utf-8').splitlines()] if history_path.exists() else []
    if [r['epoch'] for r in prior] == list(range(1, epoch)):
        with history_path.open('a', encoding='utf-8') as handle:
            history_line(handle, last['record'])
    elif [r['epoch'] for r in prior] != list(range(1, epoch + 1)):
        raise ValueError('History is inconsistent with the recovery checkpoint')
    return epoch + 1, best, last['best_validation'], last['patience_trigger_epoch']


def budget_for(arm):
    return dict(FAST_BUDGET, epochs=10, patience=4) if arm == 'c5' else FAST_BUDGET.copy()


def fit(arm, model, stats, train, warm, out, compute, resume):
    budget = budget_for(arm)
    rng = torch.Generator().manual_seed(SEED)
    train_loader = train.loader(budget['batch_size'], rng)
    val_loader = warm.loader(budget['evaluation_batch_size'])
    if arm == 'c5':
        parameters = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(parameters, lr=budget['lr'], weight_decay=budget['weight_decay'], fused=True)
    else:
        opt = make_optimizer(model, budget, fast=True)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=budget['lr_gamma'])
    first, best, best_val, stop_epoch = restore_training(model, opt, scheduler, rng, out, resume)
    last = stop_epoch or budget['epochs']
    cache_seconds = 0.
    history_path = out / 'history.jsonl'
    with ThreadPoolExecutor(max_workers=2) as executor, history_path.open('a', encoding='utf-8') as history:
        training_cache, warm_cache = None, None
        if arm == 'c5' and first <= last:
            tick = perf_counter()
            training_cache = cache_embeddings(model, train, executor)
            warm_cache = cache_embeddings(model, warm, executor)
            cache_seconds = perf_counter() - tick
            say(f'c5 cache train/warm {cache_seconds:.2f}s; no test data in frozen feature cache')
        for epoch in range(first, last + 1):
            start = perf_counter()
            lr = scheduler.get_last_lr()[0]
            stats_epoch = train_epoch(arm, model, train_loader, opt, stats, executor, train, training_cache)
            train_seconds = perf_counter() - start
            validation = None
            is_best = False
            if validation_due(epoch, fast=True):
                validation_result = (cache_validation(model, warm_cache) if warm_cache is not None else
                                     run_batches(model, warm, val_loader, executor))
                ce, p, y, _ = validation_result
                validation = dict(loss=ce, **compute(p, y))
                if best_val is None or (validation['F1'], -ce) > (best_val['F1'], -best_val['loss']):
                    is_best, best_val = True, validation
                    best = dict(arm=arm, protocol='fast', model_args=MODEL_ARGS, class_ids=list(range(1, CLASSES + 1)),
                                epoch=epoch, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
                    atomic_checkpoint(out / 'best.pt', best)
                if epoch - best['epoch'] >= budget['patience']:
                    stop_epoch = epoch
            scheduler.step()
            record = dict(epoch=epoch, lr=lr, train_seconds=train_seconds, seconds=perf_counter() - start,
                          **stats_epoch, validation=validation, is_best=is_best,
                          patience_trigger_epoch=stop_epoch, checkpoint_eligible=validation is not None)
            if epoch == 1 and cache_seconds:
                record['frozen_feature_cache_seconds'] = cache_seconds
            atomic_checkpoint(out / 'last.pt', dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                              scheduler=scheduler.state_dict(), best=best, best_validation=best_val,
                              patience_trigger_epoch=stop_epoch, record=record, sampler_rng=rng.get_state(),
                              cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
            history_line(history, record)
            say(f'{arm} epoch {epoch}/{budget["epochs"]} ' + json.dumps(record, allow_nan=False))
            if stop_epoch is not None:
                break
    journal = [json.loads(line) for line in history_path.read_text(encoding='utf-8').splitlines()]
    if [row['epoch'] for row in journal] != list(range(1, (stop_epoch or budget['epochs']) + 1)):
        raise ValueError('Unexpected epoch journal length')
    chosen = max((row for row in journal if row['validation'] is not None),
                 key=lambda row: (row['validation']['F1'], -row['validation']['loss']))
    if best['epoch'] != chosen['epoch'] or best_val != chosen['validation']:
        raise ValueError('The checkpoint is not the winner on warm validation')
    model.load_state_dict(best['state_dict'], strict=True)
    if arm == 'c5':
        baseline = torch.load(ANCHOR / 'best.pt', map_location='cpu', weights_only=True)['state_dict']
        for name, p in model.named_parameters():
            if not p.requires_grad:
                torch.testing.assert_close(p.detach().cpu(), baseline[name], atol=0, rtol=0)
    return best['epoch'], best_val, stop_epoch, journal


@torch.inference_mode()
def evaluate_directions(model, cohort, executor, reverse_only=False):
    """Reuse archived forward scores for the baseline; candidates are encoded once."""
    model.eval()
    ce = torch.zeros((), device='cuda', dtype=torch.float64)
    forward, probabilities, reverse, labels = [], [], [], []
    loader = cohort.loader(FAST_BUDGET['evaluation_batch_size'])
    for h, t, cross, y in prefetch(cohort, loader, executor):
        h, t, cross = (value.cuda(non_blocking=True) for value in (h, t, cross))
        if reverse_only:
            hr, tr = joint_embeddings(model, h, t, cross)
        else:
            hr, tr, attention = model.encode(h, t, cross)
            logits = model.KGE.score_all(hr, tr, attention)
            forward.append(logits)
            probabilities.append(logits.softmax(dim=1))
            ce.add_(F.cross_entropy(logits, y.cuda(non_blocking=True)), alpha=len(y))
        reverse_logits = decode(model, tr, hr)
        reverse.append(reverse_logits)
        labels.append(y.numpy())
    y = np.concatenate(labels)
    np.testing.assert_array_equal(y, cohort.y)
    reverse = torch.cat(reverse)
    require_finite(reverse, 'reverse evaluation logits')
    reverse_class = reverse.argmax(1).cpu().numpy()
    if reverse_only:
        return None, reverse_class
    return (ce.item() / len(y), torch.cat(probabilities).cpu().numpy(), y,
            torch.cat(forward).cpu().numpy()), reverse_class


def direction_metrics(pred, reverse, y, frame, stats):
    top, present = stats.partner_candidates(frame)
    collision = pred == reverse
    result = {}
    for name, group in row_groups(frame).items():
        result[name] = dict(rows=int(group.sum()), same_event_collision=float(collision[group].mean()))
        deviates = group & present & (top != y)
        errors = deviates & (pred != y)
        top1_errors = errors & (pred == top)
        n, e, wrong = map(int, (deviates.sum(), errors.sum(), top1_errors.sum()))
        result[name].update(deviates_rows=n, deviates_errors=e, deviates_top1_errors=wrong,
                            deviates_accuracy=(n-e) / n if n else None,
                            top1_error_per_row=wrong / n if n else None,
                            top1_error_among_errors=wrong / e if e else None)
    return result


def reverse_artifact(out, rows, reverse):
    path = out / 'reverse-test-predictions.npz'
    if not path.exists():
        pending = out / 'reverse-test-predictions.pending.npz'
        np.savez_compressed(pending, row=rows.index.to_numpy(), reverse_top1=reverse)
        pending.replace(path)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['row'], rows.index)
        result = saved['reverse_top1']
    if result.shape != (len(rows),) or ((result < 0) | (result >= CLASSES)).any():
        raise ValueError('Invalid reverse score artifact')
    return result


class ColdEvaluation:
    def __init__(self, train, test, collate, stats, lock):
        self.train, self.test, self.collate, self.stats, self.lock = train, test, collate, stats, lock
        self.frame, self.baseline_slices, self.baseline_diagnostic = None, None, None

    def prepare(self, executor):
        if self.frame is not None:
            return
        fingerprints, sizes = chemistry(drug_ids(self.train) | drug_ids(self.test))
        self.frame, _ = group_test_drugs(self.train, self.test, fingerprints, sizes)
        out = OUTPUT / 'baseline' / f'seed-{SEED}'
        out.mkdir(parents=True, exist_ok=True)
        baseline = read(ANCHOR / 'slice-metrics.json')
        if baseline['archived_scores_sha256'] != self.lock['files_sha256']['test-scores.npz']:
            raise ValueError('Baseline slices were not generated from the locked score file')
        self.baseline_slices = {key: row['arm'] for key, row in baseline['slices'].items()}
        path = out / 'c-diagnostics.json'
        if path.exists():
            saved = read(path)
            if saved['anchor'] != self.lock:
                raise ValueError('Stored baseline diagnostics refer to a different baseline')
            self.baseline_diagnostic = saved['mechanisms']
            return
        say('baseline_fast diagnostic: cached forward scores and one reverse-only inference pass')
        with np.load(ANCHOR / 'test-scores.npz') as scores:
            baseline_pred = scores['p'].argmax(1)
        model = build_model('baseline')
        _, reverse = evaluate_directions(model, IndexedRows(self.test, self.collate), executor, reverse_only=True)
        reverse = reverse_artifact(out, self.test, reverse)
        y = self.test.Y.to_numpy()
        self.baseline_diagnostic = direction_metrics(baseline_pred, reverse, y, self.frame, self.stats)
        write(path, dict(arm='baseline_fast', seed=SEED, anchor=self.lock, mechanisms=self.baseline_diagnostic,
                         forward_source='archived test-scores.npz', reverse_source='one reused-encoder reverse-only pass'))

    def compare(self, p, y, reverse):
        result = slice_score(p, y, self.frame, class_groups(self.train))
        slices = {key: dict(arm=row, baseline=self.baseline_slices[key],
                            delta={name: row[name] - self.baseline_slices[key][name] for name in SUMMARY_NAMES})
                  for key, row in result.items()}
        diagnostics = direction_metrics(p.argmax(1), reverse, y, self.frame, self.stats)
        keys = ('same_event_collision', 'deviates_accuracy', 'top1_error_per_row', 'top1_error_among_errors')
        mechanisms = {}
        for group, values in diagnostics.items():
            baseline = self.baseline_diagnostic[group]
            delta = {key: values[key] - baseline[key] if values[key] is not None and baseline[key] is not None
                     else None for key in keys}
            mechanisms[group] = dict(arm=values, baseline=baseline, delta=delta)
        return slices, mechanisms


def config_for(arm, model, stats, lock):
    budget = budget_for(arm)
    return dict(arm=arm, seed=SEED, protocol='fast', **budget, model_args=MODEL_ARGS,
                parameters=BASELINE_PARAMS, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                technique=DETAILS[arm], reference_paper=REFERENCES.get(arm), initialization='baseline_fast best.pt' if arm == 'c5' else 'seed-42 scratch',
                frozen_feature_cache='train and warm only; fp32 eval-mode encoder' if arm == 'c5' else None,
                optimizer='torch.optim.Adam(fused=True)', scheduler='ExponentialLR',
                dtype='float32', train_autocast='bfloat16', tf32=False, device=torch.cuda.get_device_name(),
                python=sys.executable, torch=str(torch.__version__), pyg=torch_geometric.__version__,
                checkpoint_rule='warm-val Macro-F1 then unmodified float32 CE, true patience measured in epochs',
                validation_epochs=[e for e in range(1, budget['epochs'] + 1) if validation_due(e, True)],
                sources_sha256={Path(__file__).name: sha(Path(__file__)), **lock['original_sources_sha256']},
                objective_settings=dict(alpha=ALPHA if arm == 'c1' else None,
                                        prior_tau=PRIOR_TAU if arm in ('c2', 'c5') else None,
                                        beta=BETA if arm in ('c3', 'c4', 'c5') else None,
                                        margin=MARGIN if arm in ('c3', 'c4', 'c5') else None,
                                        weighted_shortcut=FINETUNE_WEIGHT if arm == 'c5' else AUX_WEIGHT if arm == 'c3' else 0.,
                                        weighted_antisym=FINETUNE_WEIGHT if arm == 'c5' else AUX_WEIGHT if arm == 'c4' else 0.),
                train_local_ops='disjoint graph union; C5 frozen embeddings use the original eval-mode encoder',
                split_sha256=lock['split_sha256'], baseline_fast=lock,
                train_statistics=stats.meta)


def run(arm, train, warm, test, collate, stats, lock, cold_eval, compute, split_bytes):
    out = OUTPUT / arm / f'seed-{SEED}'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'metrics.json').exists():
        raise ValueError(f'{arm} already has a completed result')
    model = build_model(arm)
    config = config_for(arm, model, stats, lock)
    resume = (out / 'config.json').exists()
    if resume:
        if config != read(out / 'config.json') or sha(out / 'split.json') != lock['split_sha256']:
            raise ValueError(f'{arm} resume provenance mismatch')
    else:
        split = out / 'split.json'
        if not split.exists():
            with split.open('xb') as handle:
                handle.write(split_bytes)
        elif split.read_bytes() != split_bytes:
            raise ValueError(f'{arm} output split differs from the archive')
        write(out / 'config.json', config)
    say(f'{arm} seed {SEED} begin at {out}')
    indexed_train, indexed_warm, indexed_test = TrainRows(train, collate), IndexedRows(warm, collate), IndexedRows(test, collate)
    best, val, stopped, journal = fit(arm, model, stats, indexed_train, indexed_warm, out, compute, resume)
    say(f'{arm} selected epoch {best}/{len(journal)}; exporting fp32 scores and diagnostics')
    with ThreadPoolExecutor(max_workers=2) as executor:
        validation = run_batches(model, indexed_warm, indexed_warm.loader(512), executor, save_logits=True)
        final, reverse = evaluate_directions(model, indexed_test, executor)
        cold_eval.prepare(executor)
    _, vp, vy = write_scores(out, 'validation', warm, validation)
    test_loss, p, y = write_scores(out, 'test', test, final)
    reverse = reverse_artifact(out, test, reverse)
    np.testing.assert_allclose(compute(vp, vy)['F1'], val['F1'], atol=1e-4, rtol=0)
    slices, mechanisms = cold_eval.compare(p, y, reverse)
    actual = dict(loss=test_loss, **compute(p, y))
    np.testing.assert_allclose([actual['F1'], actual['AUPR']],
                               [slices['All']['arm'][key] for key in ('F1', 'AUPR')], rtol=0, atol=1e-12)
    outputs = {
        'slice-metrics.json': dict(arm=arm, seed=SEED, protocol='fast', reference='baseline_fast',
                                  archived_metrics=lock['metrics'], archived_scores=str(ANCHOR / 'test-scores.npz'),
                                  archived_scores_sha256=lock['files_sha256']['test-scores.npz'], slices=slices),
        'c-diagnostics.json': dict(arm=arm, seed=SEED, anchor=lock,
                                   definitions=dict(collision='same forward/reverse argmax on identical pairs',
                                                    deviates='true event differs from known-partner train-only role Top-1',
                                                    top1_error_among_errors='top-1 shortcut errors / all deviates errors',
                                                    top1_error_per_row='top-1 shortcut errors / all deviates rows'),
                                   slices=slices, mechanisms=mechanisms),
    }
    for name, result in outputs.items():
        if not (out / name).exists():
            write(out / name, result)
    metrics = dict(arm=arm, seed=SEED, protocol='fast', best_epoch=best, actual_epochs=len(journal),
                   patience_trigger_epoch=stopped, validation=val, test=actual,
                   evaluated_rows={'validation': len(vy), 'test': len(y)},
                   train_compute_seconds=sum(row['seconds'] for row in journal),
                   frozen_feature_cache_seconds=sum(row.get('frozen_feature_cache_seconds', 0) for row in journal))
    write(out / 'metrics.json', metrics)
    say(f'{arm} complete ' + json.dumps(dict(**metrics,
        all_delta=slices['All']['delta'], g3_delta=slices['G3']['delta'],
        collision=mechanisms['All']['arm']['same_event_collision'],
        shortcut=mechanisms['All']['arm']['top1_error_among_errors']), allow_nan=False))


def rate(value, delta=False):
    return '—' if value is None else (f'{100*value:+.2f}' if delta else f'{100*value:.2f}')


def table(lines, labels, rows):
    lines.extend(['| ' + ' | '.join(labels) + ' |', '| ' + ' | '.join(['---'] * len(labels)) + ' |'])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)


def leaderboard(lock):
    folders = {arm: OUTPUT / arm / f'seed-{SEED}' for arm in ARMS}
    if any(not (path / 'metrics.json').exists() for path in folders.values()):
        return
    entries = {}
    for arm, folder in folders.items():
        cfg, metric, slices, diagnostic = (read(folder / name) for name in
                                          ('config.json', 'metrics.json', 'slice-metrics.json', 'c-diagnostics.json'))
        if (cfg['baseline_fast'] != lock or diagnostic['anchor'] != lock or cfg['split_sha256'] != ANCHOR_SPLIT
                or slices['archived_scores_sha256'] != lock['files_sha256']['test-scores.npz']
                or set(slices['slices']) != set(SLICES)):
            raise ValueError(f'{arm} leaderboard source does not match baseline_fast')
        delta = slices['slices']['All']['delta']
        entries[arm] = dict(metrics=metric, slices=slices['slices'],
                            mechanisms=diagnostic['mechanisms'], objective=cfg['objective_settings'],
                            trainable_parameters=cfg['trainable_parameters'],
                            dual_improvement=delta['F1'] > 0 and delta['AUPR'] > 0)
    ordered = sorted(ARMS, key=lambda arm: -entries[arm]['metrics']['test']['F1'])
    baseline = read(OUTPUT / 'baseline' / f'seed-{SEED}' / 'c-diagnostics.json')
    lines = ['# 阶段 4B · 问题 C 加速初赛 seed 42', '',
             '对照为阶段 4A 归档 baseline_fast。Δ 使用完全相同的测试行，单位为百分点。'
             '全量 F1 与 AP 同时提升记为双升。C5 使用冻结编码器的十轮解码器精调预算。',
             '', '## 全量结果', '']
    base = lock['metrics']
    overall = [('baseline_fast', 30, 30, rate(base['F1']), rate(base['AUPR']), '—', '—', '对照')]
    for arm in ordered:
        entry = entries[arm]
        m, d = entry['metrics'], entry['slices']['All']['delta']
        overall.append((arm.upper(), m['best_epoch'], m['actual_epochs'], rate(m['test']['F1']),
                        rate(m['test']['AUPR']), rate(d['F1'], True), rate(d['AUPR'], True),
                        '双升' if entry['dual_improvement'] else '未双升'))
    table(lines, ['候选', '最佳轮', '实跑轮', 'F1 %', 'AP %', 'ΔF1', 'ΔAP', '全量判定'], overall)

    lines.extend(['', '## 角色捷径与反向碰撞', '',
                  'Top-1 错猜按偏离组全体和偏离组错误分别计算。冷药在 Head 时使用已知 Tail 搭档的训练剖面，反之亦然。', ''])
    rows = []
    diagnostics = [('baseline_fast', {group: dict(arm=value) for group, value in baseline['mechanisms'].items()})]
    diagnostics.extend((arm.upper(), entries[arm]['mechanisms']) for arm in ordered)
    for arm, groups in diagnostics:
        for group in ('All', 'G3'):
            point = groups[group]['arm']
            delta = groups[group].get('delta', {})
            rows.append((arm, group, point['deviates_rows'],
                         rate(point['same_event_collision']), rate(delta.get('same_event_collision'), True),
                         rate(point['deviates_accuracy']), rate(delta.get('deviates_accuracy'), True),
                         rate(point['top1_error_per_row']), rate(point['top1_error_among_errors']),
                         rate(delta.get('top1_error_among_errors'), True)))
    table(lines, ['候选', '切片', '偏离组记录', '反向碰撞 %', 'Δ碰撞', '偏离准确率 %', 'Δ准确率',
                  '错猜占偏离组 %', '错猜占偏离组错误 %', 'Δ错猜占错误'], rows)

    lines.extend(['', '## 逐切片配对结果', ''])
    rows = []
    for arm in ordered:
        for group in SLICES:
            point = entries[arm]['slices'][group]
            rows.append((arm.upper(), group, *(rate(point['arm'][key]) for key in SUMMARY_NAMES),
                         *(rate(point['delta'][key], True) for key in SUMMARY_NAMES)))
    table(lines, ['候选', '切片', 'F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall'], rows)
    lines.extend(['', '## 训练时间与选择口径', '',
                  '训练使用 bf16 autocast，验证和落盘使用 fp32 原始 logits，所有样本权重、先验和搭档标签仅由外层 train 构建。'
                  'C4/C5 反向解码复用同一次编码，详见 smoke.json 的显式翻转等价检查。', ''])
    rows = [(arm.upper(), f"{entries[arm]['metrics']['train_compute_seconds'] / 60:.2f}",
             f"{entries[arm]['metrics']['frozen_feature_cache_seconds']:.2f}",
             entries[arm]['metrics']['patience_trigger_epoch'] or '—') for arm in ordered]
    table(lines, ['候选', '训练与验证分钟', '冻结缓存构建秒数', '早停轮'], rows)
    payload = dict(seed=SEED, protocol='fast', baseline_fast=lock,
                   baseline_mechanisms=baseline['mechanisms'], order_by_test_f1=ordered, arms=entries)
    if not (OUTPUT / 'leaderboard.json').exists():
        write(OUTPUT / 'leaderboard.json', payload)
    if not (OUTPUT / 'leaderboard.md').exists():
        with (OUTPUT / 'leaderboard.md').open('x', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')
    say(f'Completed leaderboard {OUTPUT / "leaderboard.md"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke-all', action='store_true')
    mode.add_argument('--run-all', action='store_true')
    mode.add_argument('--arm', choices=(*ARMS, 'c2_fp'))
    parser.add_argument('--seed', type=int, choices=(SEED,), default=SEED)
    parser.add_argument('--protocol', choices=('fast',), default='fast')
    args = parser.parse_args()
    if args.arm == 'c2_fp':
        from run_v2_race_b_v2 import main as race_b_v2
        return race_b_v2(['--arm', 'c2_fp', '--seed', str(args.seed), '--protocol', args.protocol])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error('Fast protocol requires native CUDA BF16')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with threadpool_limits(limits=4):
        rows, collate, split_fn, compute = data()
        splits, audit, split_path, split_bytes, digest = locked_split(rows, split_fn, SEED)
        anchor = baseline_lock(splits, split_path, digest)
        train, warm, test = splits
        stats = TrainStatistics(train)
        anchor['original_row_hash'] = audit['row_index_sha256']['train']
        if anchor['original_row_hash'] != stats.meta['row_index_sha256']:
            raise ValueError('Outer-train statistics came from an unexpected row universe')
        if args.smoke_all:
            smoke_all(train, collate, stats, anchor)
        else:
            evaluator = ColdEvaluation(train, test, collate, stats, anchor)
            for arm in ARMS if args.run_all else (args.arm,):
                if not (OUTPUT / arm / f'seed-{SEED}' / 'metrics.json').exists():
                    run(arm, train, warm, test, collate, stats, anchor, evaluator, compute, split_bytes)
            leaderboard(anchor)


if __name__ == '__main__':
    main()

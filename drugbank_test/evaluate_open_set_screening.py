"""Full directed open-set screening with frozen conditional DDI86 typing."""

import argparse
import hashlib
import inspect
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs
from scipy.sparse import csr_matrix
from scipy.special import expit, logit, xlogy
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids
from audit_p42_repeat import read_json
from audit_p83_label_transfer import K, mechanism_matrix, partner_index
from benchmark_stage1_negatives import (BATCH_SIZE, EPOCHS, GAMMA, INNER_SEED, LR, MODEL_ARGS, NEG_RATIO,
                                       RECALL_KS, WEIGHT_DECAY, NegativePools, batches, hash_array, per_drug,
                                       predict, save_json, save_torch, train_epoch, train_pairs)
from evaluate_nonparametric_ddi86 import p10_fusion
from evaluate_route2_f1 import EXPERTS, StackInputs, Streams
from evaluate_single_cold_p10_gate import full_support, neighbor_quality
from nonparametric_ddi86 import GRAPH_K, WALK_DECAY, Retrieval, normalize, top_weights
from p1_group_metrics import N_CLASSES, interval
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import GRAPH_CACHE, SA_DDI, CollateDrugPairs, HDN_DDI, load_graphs


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / 'save/ddi86'
OUTPUT = ARCHIVE / 'open-set-screening'
FROZEN = ARCHIVE / 'frozen-three-seeds'
BASE = ARCHIVE / 'nonparametric-baselines'
FUSION = ARCHIVE / 'p10-relation-transfer/seed-0/fusion-lock.json'
CALIBRATION = ARCHIVE / 'route2-f1/calibration.json'
SEEDS = (42, 1002, 1005)
REPLICATES = 1000
S1_ARMS = ('S1_partner_prior', 'S1_knn', 'S1_diff', 'S1_hdn', 'S1_hybrid_knn', 'S1_hybrid_diff')
S2_ARMS = ('S2_knn', 'S2_p10_lookup', 'S2_p10_diff', 'S2_nonparam_stack', 'S2_hdn', 'S2_p10', 'S2_meta_stack')
CONTROLLED_S1 = ('S1_diff', 'S1_hybrid_diff')
E2E = {
    'E2E_KNN': ('S1_knn', 'S2_knn'),
    'E2E_Diff_Nonparam': ('S1_diff', 'S2_p10_diff'),
    'E2E_Nonparam_Stack': ('S1_diff', 'S2_nonparam_stack'),
    'E2E_HDN_Only': ('S1_hdn', 'S2_hdn'),
    'E2E_P10_Classic': ('S1_hybrid_knn', 'S2_p10'),
    'E2E_P10_DiffS1': ('S1_hybrid_diff', 'S2_p10'),
    'E2E_Route2_Full': ('S1_hybrid_diff', 'S2_meta_stack'),
    'Ablation_PartnerPrior_P10': ('S1_partner_prior', 'S2_p10'),
    'Ablation_NoStage1_P10': ('none', 'S2_p10'),
}
CONTROLLED_CONTRASTS = (
    ('S2_p10', 'S2_knn'), ('S2_p10', 'S2_p10_lookup'), ('S2_p10', 'S2_p10_diff'),
    ('S2_meta_stack', 'S2_nonparam_stack'), ('S2_meta_stack', 'S2_p10_diff'),
    ('S2_meta_stack', 'S2_knn'), ('S2_meta_stack', 'S2_p10'),
)
E2E_CONTRASTS = (
    ('E2E_P10_Classic', 'E2E_KNN'), ('E2E_P10_DiffS1', 'E2E_Diff_Nonparam'), ('E2E_P10_DiffS1', 'E2E_KNN'),
    ('E2E_Route2_Full', 'E2E_KNN'), ('E2E_Route2_Full', 'E2E_Diff_Nonparam'),
    ('E2E_Route2_Full', 'E2E_Nonparam_Stack'), ('E2E_Route2_Full', 'E2E_HDN_Only'),
    ('E2E_Route2_Full', 'E2E_P10_DiffS1'), ('E2E_P10_DiffS1', 'Ablation_NoStage1_P10'),
    ('E2E_P10_DiffS1', 'Ablation_PartnerPrior_P10'),
)
S1_CONTRASTS = (('S1_hybrid_diff', 'S1_diff'), ('S1_hybrid_knn', 'S1_knn'), ('S1_hybrid_diff', 'S1_knn'))


@dataclass
class Grid:
    known: np.ndarray
    cold: np.ndarray

    @property
    def width(self):
        return 2 * len(self.known)

    @property
    def shape(self):
        return len(self.cold), self.width

    @property
    def size(self):
        return len(self.cold) * self.width

    def pairs(self, indices, offsets=None):
        if offsets is None:
            offsets = np.arange(self.size)
        n = len(self.known)
        cold = indices[n + offsets // self.width]
        partner = indices[offsets % n]
        cold_head = offsets % self.width < n
        return np.where(cold_head, cold, partner), np.where(cold_head, partner, cold)

    def map_test(self, test):
        head, tail = self.pairs(np.r_[self.known, self.cold])
        known = dict(zip(self.known, range(len(self.known))))
        cold = dict(zip(self.cold, range(len(self.cold))))
        head_cold, tail_cold = test.ID1.isin(cold), test.ID2.isin(cold)
        if not (head_cold ^ tail_cold).all():
            raise ValueError('A frozen test row does not have exactly one held-out cold endpoint')
        cold_drugs = test.ID1.where(head_cold, test.ID2)
        partners = test.ID2.where(head_cold, test.ID1)
        if not partners.isin(known).all():
            raise ValueError('A frozen test partner is outside the training drug grid')
        pos = (cold_drugs.map(cold).to_numpy() * self.width
               + tail_cold.to_numpy() * len(self.known) + partners.map(known).to_numpy())
        np.testing.assert_array_equal(head[pos], test.ID1)
        np.testing.assert_array_equal(tail[pos], test.ID2)
        codes = np.unique(pos * N_CLASSES + test.Y.to_numpy())
        return pos, codes, cold_drugs.to_numpy()


def cohort(rows, split, seed):
    name = f'seed-{seed}'
    lock, = (FROZEN / name / 'hdn').glob(f'run-*/{name}/split.json')
    parts, audit = split(rows, seed)
    groups = ('train', 'validation', 'test')
    hashes = {key: hash_array(part.index.to_numpy(dtype='<i8')) for key, part in zip(groups, parts)}
    sizes = {key: len(part) for key, part in zip(groups, parts)}
    frozen = read_json(lock)
    if dict(**audit, row_index_sha256=hashes, split_sizes=sizes) != frozen:
        raise ValueError(f'{name} does not match its frozen split')
    train, _, test = parts
    grid = Grid(np.asarray(sorted(drug_ids(train))), np.asarray(sorted(frozen['held_out_drug_ids'])))
    if np.intersect1d(grid.known, grid.cold).size:
        raise ValueError(f'{name} training and held-out drugs overlap')
    return train, test, grid, fingerprint(lock), hashes


def setup(rows, grid, profiles):
    ids = np.r_[grid.known, grid.cold]
    graphs = CollateDrugPairs(*load_graphs(GRAPH_CACHE, set(ids)))
    indices = np.asarray([graphs.drug_indices[drug] for drug in ids])
    fps, _ = chemistry(set(ids))
    reference = [fps[drug] for drug in grid.known]
    morgan = np.array([DataStructs.BulkTanimotoSimilarity(fps[drug], reference) for drug in ids])
    target = np.nan_to_num(mechanism_matrix(ids, grid.known, profiles)[0])
    n = len(grid.known)
    index = {drug: i for i, drug in enumerate(grid.known)}
    h, t = (rows[key].map(index).to_numpy(dtype=np.int64) for key in ('ID1', 'ID2'))
    adjacency = np.zeros((n, n), dtype=bool)
    adjacency[h[h != t], t[h != t]] = True
    return graphs, indices, adjacency, (morgan[:n], target[:n]), (morgan[n:], target[n:])


def walks(train_sim, cold_sim, hops):
    """Cache the training-drug walks shared by existence and conditional retrieval."""
    result = {}
    for channel, known, cold in zip(('morgan', 'target'), train_sim, cold_sim):
        graph = known.copy()
        np.fill_diagonal(graph, 0)
        incoming = csr_matrix(top_weights(graph, GRAPH_K).T)
        walk = top_weights(cold, GRAPH_K)
        accumulated = walk.copy()
        for step in range(1, max(hops) + 1):
            walk = (incoming @ walk.T).T
            accumulated += WALK_DECAY ** step * walk
            if step in hops:
                result[channel, step] = accumulated.copy()
    return result


def stage1_train(path, stamp, seed, model_args, adjacency, train_sim, graphs, indices, executor):
    checkpoint = path / 'stage1_mixed_hard.pt'
    code = stamp['sha256']
    state = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint.exists() else None
    if state is not None:
        if state['training_lock_sha256'] != code or state['model_args'] != model_args:
            raise ValueError(f'Stage 1 checkpoint does not match {path.name} training lock')
        if state['epoch'] == EPOCHS:
            return state
    pool = NegativePools(adjacency, *train_sim)
    torch.manual_seed(seed)
    model = HDN_DDI(**model_args).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=GAMMA)
    history = [] if state is None else state['history']
    if state is not None:
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
    if history:
        print(f'{path.name} resuming Stage 1 after epoch {len(history)}', flush=True)
    for epoch in range(len(history) + 1, EPOCHS + 1):
        start = perf_counter()
        torch.manual_seed(seed + epoch)
        lr = optimizer.param_groups[0]['lr']
        order = train_pairs(pool, 'mixed_hard_bce', epoch, indices)
        stats = train_epoch(model, optimizer, graphs, order, executor, 'mixed_hard_bce', None)
        scheduler.step()
        history.append(dict(epoch=epoch, lr=lr, seconds=perf_counter() - start, **stats))
        save_torch(checkpoint, dict(training_lock_sha256=code, model_args=model_args, epoch=epoch,
                                    model=model.state_dict(), optimizer=optimizer.state_dict(),
                                    scheduler=scheduler.state_dict(), history=history, negative_pools=pool.audit))
        print(f"{path.name} Stage 1 epoch {epoch:02d}/{EPOCHS} loss {stats['loss']:.5f}, "
              f"{history[-1]['seconds']:.1f}s", flush=True)
    return torch.load(checkpoint, map_location='cpu', weights_only=True)


def stage1_scores(path, checkpoint, grid, adjacency, cold_sim, diffusion, graphs, val_pairs, executor):
    score_path = path / 'stage1_scores.npz'
    checkpoint_sha = fingerprint(path / 'stage1_mixed_hard.pt')['sha256']
    if score_path.exists():
        with np.load(score_path) as z:
            np.testing.assert_array_equal(z['checkpoint_sha256'], checkpoint_sha)
            np.testing.assert_array_equal(z['known_drugs'], grid.known)
            np.testing.assert_array_equal(z['cold_drugs'], grid.cold)
            scores = {name: z[name] for name in S1_ARMS}
            if any(values.shape != (grid.size,) or not np.isfinite(values).all() for values in scores.values()):
                raise ValueError(f'Invalid Stage 1 score cache {score_path}')
            return scores
    print(f'{path.name} Stage 1 FP32 inference over {grid.size:,} candidates', flush=True)
    model = HDN_DDI(**checkpoint['model_args']).cuda()
    model.load_state_dict(checkpoint['model'])
    logits = predict(model, graphs, val_pairs, executor)
    n = len(grid.known)
    prior_shift = logit(adjacency.sum() / (n * (n - 1))) - logit(1 / (1 + NEG_RATIO))
    hdn = expit(logits.astype(float) + prior_shift)
    a = adjacency.astype(float)

    def vote(weights):
        return np.stack((weights @ a, weights @ a.T), axis=1).ravel()

    degree = np.stack((a.sum(0), a.sum(1))) / n
    morgan, target = (top_weights(sim, 20) for sim in cold_sim)
    knn = vote(np.where(target.any(1)[:, None], target, morgan))
    chem_walk, target_walk = (normalize(diffusion[channel, 4]) for channel in ('morgan', 'target'))
    diff = vote(np.where(target_walk.any(1)[:, None], target_walk, chem_walk))
    scores = dict(S1_partner_prior=np.tile(degree.ravel(), len(grid.cold)), S1_knn=knn, S1_diff=diff,
                  S1_hdn=hdn, S1_hybrid_knn=.75 * knn + .25 * hdn, S1_hybrid_diff=.75 * diff + .25 * hdn)
    scores = {name: p.astype(np.float32) for name, p in scores.items()}
    pending = score_path.with_suffix('.pending.npz')
    np.savez_compressed(pending, **scores, logits=logits, checkpoint_sha256=checkpoint_sha,
                        known_drugs=grid.known, cold_drugs=grid.cold, prior_shift=prior_shift)
    pending.replace(score_path)
    return scores


class GridVotes(Retrieval):
    """Apply the archived conditional vote to a block of full-grid rows."""

    def __init__(self, grid, first, stop, bank, prior, cold_sim):
        n, c = len(grid.known), stop - first
        self.similarities = dict(zip(('morgan', 'target'), (sim[first:stop] for sim in cold_sim)))
        self.prior = np.broadcast_to(prior, (c * grid.width, N_CLASSES)).copy()
        self.groups = []
        cold_rows = np.arange(c)
        for direction, role in enumerate(('head', 'tail')):
            for partner, drug in enumerate(grid.known):
                entry = bank.get((drug, role))
                if entry is not None:
                    refs, labels = entry
                    rows = cold_rows * grid.width + direction * n + partner
                    self.groups.append((rows, np.ix_(cold_rows, refs), labels))
                    self.prior[rows] = labels.mean(0)


@torch.inference_mode()
def infer_stage2(checkpoint, graphs, pairs, executor):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (saved['model_args'] != dict(MODEL_ARGS, in_features=graphs.features.shape[1], rel_total=N_CLASSES)
            or saved['class_ids'] != list(range(1, N_CLASSES + 1))):
        raise ValueError('Frozen Stage 2 architecture or class order differs')
    torch.set_float32_matmul_precision('highest')
    model = HDN_DDI(**saved['model_args']).cuda().eval()
    model.load_state_dict(saved['state_dict'])
    head, tail = pairs
    result = np.empty((len(head), N_CLASSES), dtype=np.float32)
    batch_pairs = ((head[i:i+BATCH_SIZE], tail[i:i+BATCH_SIZE], i) for i in range(0, len(head), BATCH_SIZE))
    for batch, offset in batches(graphs, batch_pairs, executor):
        p = model.classify(*(g.to('cuda', non_blocking=True) for g in batch)).softmax(1).cpu().numpy()
        result[offset:offset+len(p)] = p
    if not np.isfinite(result).all():
        raise ValueError('Stage 2 produced non-finite probabilities')
    return result


def hdn_cache(path, checkpoint, grid, graphs, pairs, executor):
    score_path = path / 'frozen-stage2-hdn.npy'
    lock_path = path / 'frozen-stage2-hdn.json'
    locks = dict(checkpoint=fingerprint(checkpoint), known=hash_array(grid.known), cold=hash_array(grid.cold),
                 graph_blob=fingerprint(GRAPH_CACHE)['sha256'], batch_size=BATCH_SIZE, scoring='CUDA FP32')
    if lock_path.exists():
        lock = read_json(lock_path)
        if lock['inputs'] != locks or lock['scores'] != fingerprint(score_path):
            raise ValueError(f'Stage 2 HDN cache differs from its lock at {path}')
    else:
        print(f'{path.name} frozen Stage 2 FP32 inference over {grid.size:,} candidates', flush=True)
        p = infer_stage2(checkpoint, graphs, pairs, executor)
        pending = score_path.with_suffix('.pending.npy')
        np.save(pending, p, allow_pickle=False)
        pending.replace(score_path)
        save_json(lock_path, dict(inputs=locks, scores=fingerprint(score_path)))
    p = np.load(score_path, mmap_mode='r')
    if p.shape != (grid.size, N_CLASSES) or p.dtype != np.float32:
        raise ValueError('Unexpected frozen Stage 2 cache shape or precision')
    return p


def conditional_scores(train, grid, cold_sim, diffusion, hdn, settings, fusion, calibration, cold_count=None):
    cold_count = len(grid.cold) if cold_count is None else cold_count
    n = len(grid.known)
    result = {name: np.empty((len(hdn), N_CLASSES), dtype=np.float32) for name in S2_ARMS if name != 'S2_hdn'}
    result['S2_hdn'] = hdn
    prior = np.bincount(train.Y, minlength=N_CLASSES).astype(float) / len(train)
    bank, support = partner_index(train, grid.known), full_support(train)
    for first in range(0, cold_count, 8):
        stop = min(cold_count, first+8)
        take = slice(first * grid.width, stop * grid.width)
        local_hdn = hdn[take]
        retrieval = GridVotes(grid, first, stop, bank, prior, cold_sim)
        fixed, (chemical, target) = retrieval.knn(K)
        lookup = fixed['target_then_morgan_knn']
        knn = {K: fixed}
        for k in sorted({settings[key] for key in ('target_then_morgan_knn', 'target_knn', 'morgan_knn')} - {K}):
            knn[k] = retrieval.knn(k)[0]
        propagated = {}
        for hop in sorted({settings[name] for name in ('target_then_morgan_propagation', 'p10_diffusion_backoff')}):
            chem_vote, chem_support = retrieval.vote(diffusion['morgan', hop][first:stop])
            target_vote, target_support = retrieval.vote(diffusion['target', hop][first:stop])
            propagated[hop] = np.where(target_support[:, None], target_vote, chem_vote), target_support | chem_support
        propagation, prop_support = propagated[settings['target_then_morgan_propagation']]
        diff_backoff = propagated[settings['p10_diffusion_backoff']][0]
        frame = pd.DataFrame(dict(partner=np.tile(grid.known, 2*(stop-first)),
                                  cold_role=np.tile(np.repeat(('head', 'tail'), n), stop-first)))
        geometry = neighbor_quality(retrieval, frame, support, target)
        best = {name: np.zeros(len(frame)) for name in ('target', 'morgan')}
        for offsets, ix, _ in retrieval.groups:
            for name in best:
                best[name][offsets] = retrieval.similarities[name][ix].max(1)
        features = np.column_stack((geometry, lookup.max(1), local_hdn.max(1),
                                    .5*np.abs(lookup-local_hdn).sum(1), -xlogy(lookup, lookup).sum(1),
                                    -xlogy(local_hdn, local_hdn).sum(1), best['target'], best['morgan'],
                                    target, chemical))
        active = np.column_stack((target, chemical, prop_support, np.ones((len(frame), 2), dtype=bool)))
        experts = dict(zip(EXPERTS, (knn[settings['target_knn']]['target_knn'], knn[settings['morgan_knn']]['morgan_knn'],
                                    propagation, retrieval.prior, local_hdn)))
        block_scores = dict(S2_knn=knn[settings['target_then_morgan_knn']]['target_then_morgan_knn'],
                            S2_p10_lookup=lookup, S2_p10_diff=p10_fusion(diff_backoff, fixed, chemical, target, fusion),
                            S2_p10=p10_fusion(local_hdn, fixed, chemical, target, fusion))
        for family, name in (('meta_stack', 'S2_meta_stack'), ('nonparam_stack', 'S2_nonparam_stack')):
            stack = StackInputs(Streams(frame, experts, features, active, target, chemical), family)
            block_scores[name] = stack.predict(slice(None), calibration['stacks'][family+'_linear']['raw_fit'])
        for name, p in block_scores.items():
            if not np.isfinite(p).all() or (p < 0).any():
                raise ValueError(f'Invalid conditional probabilities for {name}')
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6, rtol=0)
            result[name][take] = p
    return result


def archive_check(seed, test, grid_pos, cold_drugs, groups, scores, row_mask=None):
    folder = BASE / f'seed-{seed}'
    path = folder / 'test-scores.npz'
    artifact = fingerprint(path)
    if artifact != read_json(folder / 'results.json')['score_archive']:
        raise ValueError(f'{path} differs from its archived hash')
    mask = slice(None) if row_mask is None else row_mask
    differences = {}
    with np.load(path) as expected:
        for key, values in (('row', test.index), ('y', test.Y), ('head', test.ID1), ('tail', test.ID2),
                            ('cold_drug', cold_drugs), ('group', groups[grid_pos])):
            np.testing.assert_array_equal(expected[key], values, err_msg=key)
        checks = (('S2_hdn', 'HDN', 2e-5), ('S2_p10_lookup', 'p10_lookup', 1e-6),
                  ('S2_knn', 'target_then_morgan_knn', 1e-6), ('S2_p10_diff', 'p10_diffusion_backoff', 1e-6))
        positions = grid_pos[mask]
        for arm, key, tolerance in checks:
            p = scores[arm][positions]
            archived = expected[key][mask]
            differences[arm] = float(np.abs(p-archived).max())
            np.testing.assert_allclose(p, archived, atol=tolerance, rtol=0, err_msg=f'seed-{seed} {arm}')
        # Audit fusion arithmetic separately from FP32 HDN drift due to the new batch layout.
        # The fixed-input adjustment is only a verification calculation.
        coefficient = np.where(expected['target_neighbor'][mask], .25,
                               np.where(expected['morgan_neighbor'][mask], .15, 1.))
        offset = coefficient[:, None] * (scores['S2_hdn'][positions].astype(float)-expected['HDN'][mask])
        live = scores['S2_p10'][positions]
        archived_p10 = expected['P10'][mask]
        residual = live - offset - archived_p10
        np.testing.assert_allclose(residual, 0, atol=1e-6, rtol=0, err_msg=f'seed-{seed} P10 fusion residual')
        raw_delta = np.abs(live - archived_p10)
        differences['S2_p10'] = float(raw_delta.max())
        differences['S2_p10_fixed_input_residual'] = float(np.abs(residual).max())
    return dict(archive=artifact, checked_positive_records=len(grid_pos[mask]), max_abs_delta=differences,
                requested_p10_atol=1e-6, direct_p10_within_requested_tolerance=bool((raw_delta <= 1e-6).all()),
                direct_p10_rows_above_requested_tolerance=int((raw_delta > 1e-6).any(1).sum()))


def weighted_mean(values, weights, eligible=None):
    keep = np.isfinite(values) if eligible is None else np.isfinite(values) & eligible
    selected = weights[:, keep]
    return (selected @ values[keep]) / selected.sum(1)


def ap_draws(score, positives, clusters, weights, *, check=False):
    """Exact AP from score buckets at positive thresholds and cluster sufficient statistics."""
    if not positives.numel():
        return np.zeros(len(weights)), 0.
    score = score.contiguous()
    thresholds, inverse = torch.unique(score[positives], sorted=True, return_inverse=True)
    count, n = thresholds.numel(), weights.shape[1]
    bucket = torch.searchsorted(thresholds, score, right=True)
    count_all = torch.bincount(bucket * n + clusters, minlength=(count+1)*n).reshape(count+1, n)[1:]
    count_pos = torch.bincount(inverse * n + clusters[positives], minlength=count*n).reshape(count, n)
    # A negative between consecutive positive scores contributes at the lower positive threshold.
    # The sklearn check uses those same exact counts as weights on a compact binary sample.
    pos = count_pos.sum(1).cpu().numpy()
    neg = (count_all-count_pos).sum(1).cpu().numpy()
    s = thresholds.cpu().numpy()
    gold = average_precision_score(np.tile((1, 0), (len(s), 1)).ravel(), np.repeat(s, 2),
                                   sample_weight=np.column_stack((pos, neg)).ravel())
    if check:
        truth = np.zeros(score.numel(), dtype=bool)
        truth[positives.cpu().numpy()] = True
        exact = average_precision_score(truth, score.cpu().numpy())
        np.testing.assert_allclose(gold, exact, atol=2e-12, rtol=0)
    total_mass = (weights @ count_all.T.to(weights.dtype)).flip(1).cumsum(1)
    positive_mass = (weights @ count_pos.T.to(weights.dtype)).flip(1)
    hit_mass = positive_mass.cumsum(1)
    value = (hit_mass / total_mass.clamp_min(1e-100) * positive_mass).sum(1)
    draws = (value / hit_mass[:, -1].clamp_min(1e-100)).cpu().numpy()
    np.testing.assert_allclose(draws[0], gold, atol=2e-6, rtol=0)
    return draws, float(gold)


def auc_draws(y, scores, weights):
    truth, s = y, scores.reshape(y.shape)
    clusters, _ = np.nonzero(truth)
    pos_scores = s[truth]
    wins = np.empty((len(y), len(y)))
    for j, (t, p) in enumerate(zip(truth, s)):
        neg = np.sort(p[~t])
        below = np.searchsorted(neg, pos_scores, side='left')
        through = np.searchsorted(neg, pos_scores, side='right')
        wins[:, j] = np.bincount(clusters, .5*(below+through), minlength=len(y))
    pos = weights @ truth.sum(1)
    neg = weights @ (~truth).sum(1)
    result = ((weights @ wins) * weights).sum(1) / (pos * neg)
    np.testing.assert_allclose(result[0], roc_auc_score(y.ravel(), scores), atol=2e-6, rtol=0)
    return result


def stage1_metrics(y, arms, g3, weights, gpu_weights, clusters):
    positives = torch.as_tensor(np.flatnonzero(y), device='cuda')
    y_by_drug = y.reshape(len(g3), -1)
    report, draws = {}, {}
    for name, score in arms.items():
        per = per_drug(y_by_drug, score)
        ap, exact = ap_draws(torch.as_tensor(score, device='cuda'), positives, clusters, gpu_weights, check=True)
        d = dict(global_aupr=ap, auroc=auc_draws(y_by_drug, score, weights),
                 macro_aupr=weighted_mean(per[:, 0], weights), G3_macro_aupr=weighted_mean(per[:, 0], weights, g3))
        d.update({f'recall_at_{k}': weighted_mean(per[:, i], weights) for i, k in enumerate(RECALL_KS, 1)})
        draws[name] = d
        report[name] = {metric: float(value[0]) for metric, value in d.items()}
        report[name]['global_aupr'] = exact
    return report, draws


def exact_micro(score, codes):
    flat = score.flatten()
    threshold, positive = torch.unique(flat[codes], sorted=True, return_counts=True)
    order = torch.sort(flat).values
    total = order.numel() - torch.searchsorted(order, threshold, right=False)
    true = positive.flip(0).cumsum(0).flip(0)
    return float((positive.double() * true / total).sum() / len(codes))


def event_recall(score, codes, n_drugs):
    flat = score.reshape(n_drugs, -1)
    width = flat.shape[1]
    pos = flat.flatten()[codes]
    drug = codes // width
    totals = torch.bincount(drug, minlength=n_drugs)
    cutoff = flat.topk(min(max(RECALL_KS), width), dim=1).values
    result = {}
    for requested in RECALL_KS:
        k = min(requested, width)
        boundary = cutoff[:, k-1]
        above = (flat > boundary[:, None]).sum(1)
        ties = (flat == boundary[:, None]).sum(1)
        fraction = ((k-above) / ties.double())[drug]
        hits = (pos > boundary[drug]).double() + fraction * (pos == boundary[drug])
        recall = torch.bincount(drug, hits, minlength=n_drugs) / totals
        result[f'recall_at_{requested}'] = recall.cpu().numpy()
    return result


def joint_metrics(p, codes, clusters, g3, tail, weights, gpu_weights, *, check=False):
    score = torch.as_tensor(p, device='cuda')
    positive_codes = torch.as_tensor(codes, device='cuda')
    eligible_g3 = np.asarray(g3, dtype=float)
    all_weights = torch.cat((gpu_weights, torch.as_tensor(eligible_g3[None], device='cuda')))
    classes = torch.as_tensor(codes % N_CLASSES, device='cuda')
    pair = positive_codes // N_CLASSES
    g3_available = np.zeros(N_CLASSES, dtype=bool)
    per_class = np.zeros((len(all_weights), N_CLASSES))
    exact = np.zeros(N_CLASSES)
    for event in np.unique(codes % N_CLASSES):
        positives = pair[classes == event]
        g3_available[event] = bool((all_weights[-1, clusters[positives]] > 0).any())
        per_class[:, event], exact[event] = ap_draws(score[:, event], positives, clusters, all_weights, check=check)
    macro = per_class[:-1].mean(1)
    np.testing.assert_allclose(macro[0], exact.mean(), atol=2e-6, rtol=0)
    recall = event_recall(score, positive_codes, len(g3))
    result = dict(macro_aupr=float(exact.mean()), tail_macro_aupr=float(exact[tail].mean()),
                  G3_macro_aupr=float(per_class[-1, g3_available].mean()), micro_aupr=exact_micro(score, positive_codes))
    result.update({key: float(np.nanmean(value)) for key, value in recall.items()})
    draw = dict(macro_aupr=macro, recall_at_100=weighted_mean(recall['recall_at_100'], weights))
    np.testing.assert_allclose(draw['recall_at_100'][0], result['recall_at_100'], atol=2e-6, rtol=0)
    return result, draw


def joint_systems(s1, s2, codes, g3, tail, weights, gpu_weights, clusters):
    using = {(left, right) for left in CONTROLLED_S1 for right in S2_ARMS}
    using.update(E2E.values())
    values, draws = {}, {}
    for left, right in sorted(using, key=lambda pair: (pair[1], pair[0])):
        print(f'  {left} × {right}', flush=True)
        joint = s2[right] if left == 'none' else s2[right] * s1[left][:, None]
        point, draw = joint_metrics(joint, codes, clusters, g3, tail, weights, gpu_weights)
        values[left, right] = point
        draws[left, right] = draw
        del joint
    controlled = {left: {right: values[left, right] for right in S2_ARMS} for left in CONTROLLED_S1}
    systems = {name: values[arms] for name, arms in E2E.items()}
    return controlled, systems, draws


def contrast_results(stage1, draws):
    comparisons = {}
    for left, right in S1_CONTRASTS:
        comparisons[f'stage1/{left}_minus_{right}'] = stage1[left], stage1[right]
    for s1 in CONTROLLED_S1:
        for left, right in CONTROLLED_CONTRASTS:
            comparisons[f'{s1}/{left}_minus_{right}'] = draws[s1, left], draws[s1, right]
    for left, right in E2E_CONTRASTS:
        comparisons[f'e2e/{left}_minus_{right}'] = draws[E2E[left]], draws[E2E[right]]
    report, shared = {}, {}
    for key, (left, right) in comparisons.items():
        report[key], shared[key] = {}, {}
        for metric in left:
            delta = 100 * (left[metric] - right[metric])
            report[key][metric] = interval(delta[0], delta[1:REPLICATES+1])
            shared[key][metric] = delta[REPLICATES+1:]
    return report, shared


def smoke_metrics():
    rng = np.random.default_rng(42)
    y = np.zeros((21, N_CLASSES), dtype=bool)
    y[[0, 0, 4, 7, 8, 15, 16, 20], [0, 1, 0, 1, 2, 2, 0, 3]] = True
    scores = rng.integers(0, 6, size=y.shape).astype(np.float32) / 5
    groups = np.repeat(np.arange(3), 7)
    g3 = np.array([True, False, True])
    tail = np.arange(N_CLASSES) < 3
    weights = np.vstack((np.ones(3), rng.exponential(size=(7, 3))))
    point, draws = joint_metrics(scores, np.flatnonzero(y), torch.as_tensor(groups, device='cuda'), g3, tail,
                                 weights, torch.as_tensor(weights, device='cuda'), check=True)
    np.testing.assert_allclose(point['micro_aupr'], average_precision_score(y.ravel(), scores.ravel()),
                               atol=2e-12, rtol=0)
    recalls = per_drug(y.reshape(3, -1), scores.reshape(3, -1))
    expected_fractions = []
    for weight in weights:
        w = weight[groups]
        expected_fractions.append(sum(average_precision_score(y[:, i], scores[:, i], sample_weight=w)
                                      for i in np.flatnonzero(y.any(0))) / N_CLASSES)
    np.testing.assert_allclose(draws['macro_aupr'], expected_fractions, atol=2e-12, rtol=0)
    for i, k in enumerate(RECALL_KS, 1):
        np.testing.assert_allclose(point[f'recall_at_{k}'], np.mean(recalls[:, i]), atol=2e-12, rtol=0)
    np.testing.assert_allclose(draws['recall_at_100'], weighted_mean(recalls[:, 2], weights), atol=2e-12, rtol=0)
    g3_rows = g3[groups]
    events = np.flatnonzero(y[g3_rows].any(0))
    expected = np.mean([average_precision_score(y[g3_rows, i], scores[g3_rows, i]) for i in events])
    np.testing.assert_allclose(point['G3_macro_aupr'], expected, atol=2e-12, rtol=0)
    print('Smoke passed exact sklearn macro/micro/G3 AP, weighted AP and fractional Recall@K with ties and multi-labels',
          flush=True)
    # Exercise the full-size exact sort independently of training or frozen inference.
    torch.cuda.reset_peak_memory_stats()
    full = torch.rand((600_000, N_CLASSES), device='cuda', generator=torch.Generator(device='cuda').manual_seed(42))
    full_codes = torch.arange(100, full.numel(), 1381, device='cuda')
    measured = exact_micro(full, full_codes)
    if not 0 <= measured <= 1:
        raise ValueError('Full-size micro-AUPR smoke score is invalid')
    print(f'Smoke sorted {full.numel():,} joint entries, peak CUDA allocated '
          f'{torch.cuda.max_memory_allocated()/2**20:.0f} MiB', flush=True)


def case_inputs(seed):
    name = f'seed-{seed}'
    checkpoint, = (FROZEN / name / 'hdn').glob(f'run-*/{name}/best.pt')
    protocol = BASE / name / 'protocol.json'
    baseline = read_json(protocol)
    return checkpoint, protocol, baseline['validation']['settings']


def smoke_case(seed, train, test, grid, profiles, fusion, calibration, executor):
    checkpoint, _, settings = case_inputs(seed)
    graphs, index, _, train_sim, cold_sim = setup(train, grid, profiles)
    diffusion = walks(train_sim, cold_sim, {4, settings['target_then_morgan_propagation'],
                                           settings['p10_diffusion_backoff']})
    pos, codes, cold_drugs = grid.map_test(test)
    cold_max = cold_sim[0].max(1)
    groups = np.repeat(np.where(cold_max >= .60, 'G1', np.where(cold_max >= .40, 'G2', 'G3')), grid.width)
    count = 4
    torch.cuda.reset_peak_memory_stats()
    p = infer_stage2(checkpoint, graphs, grid.pairs(index, np.arange(count*grid.width)), executor)
    scores = conditional_scores(train, grid, cold_sim, diffusion, p, settings, fusion, calibration, cold_count=count)
    audit = archive_check(seed, test, pos, cold_drugs, groups, scores, pos < len(p))
    print(f'seed-{seed} smoke {grid.size:,} candidate positions, {len(codes):,} true pair-events, '
          f'{audit["checked_positive_records"]:,} grid-inferred positive rows verified. '
          f'HDN and retrieval maximum differences {audit["max_abs_delta"]}. '
          f'Peak CUDA allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB', flush=True)


def held_drugs(seed):
    lock, = (FROZEN / f'seed-{seed}' / 'hdn').glob(f'run-*/seed-{seed}/split.json')
    return read_json(lock)['held_out_drug_ids']


def evaluate_seed(out, seed, train, test, grid, split_lock, row_hashes, profiles, fusion, calibration,
                  inputs, shared_weights, shared_index, executor):
    path = out / f'seed-{seed}'
    path.mkdir(parents=True, exist_ok=True)
    checkpoint, protocol, settings = case_inputs(seed)
    finished, draw_path = path / 'results.json', path / 'shared-bootstrap.npz'
    run_inputs = dict(**inputs, split=split_lock, baseline=fingerprint(protocol), frozen_hdn=fingerprint(checkpoint),
                      source_scores=read_json(BASE / path.name / 'results.json')['score_archive'])
    if finished.exists():
        saved = read_json(finished)
        if saved['inputs'] == run_inputs and saved['shared_bootstrap'] == fingerprint(draw_path):
            if (saved['stage1_checkpoint'] != fingerprint(path / 'stage1_mixed_hard.pt')
                    or saved['stage1_scores'] != fingerprint(path / 'stage1_scores.npz')):
                raise ValueError(f'{path.name} Stage 1 artifacts differ from the saved evaluation')
            with np.load(draw_path) as z:
                draws = {key: z[key] for key in z.files}
            print(f'{path.name} verified completed evaluation', flush=True)
            return saved, draws
    start = perf_counter()
    graphs, index, adjacency, train_sim, cold_sim = setup(train, grid, profiles)
    if graphs.features.shape[1] != 66:
        raise ValueError('Phase 3 requires the frozen 66 graph channels')
    lock_path = path / 'stage1-training-lock.json'
    model_args = dict(MODEL_ARGS, in_features=graphs.features.shape[1])
    training_lock = dict(train_row_sha256=row_hashes['train'], known_drugs=grid.known.tolist(),
                         adjacency_sha256=hash_array(adjacency), graph=inputs['graph'], targets=inputs['targets'],
                         model_args=model_args, learning_strategy='mixed_hard_bce', epochs=EPOCHS,
                         seed=seed, negative_rng=list(INNER_SEED), lr=LR, weight_decay=WEIGHT_DECAY, gamma=GAMMA,
                         neg_ratio=NEG_RATIO, batch_size=BATCH_SIZE, sampler=inputs['phase2_sampler'],
                         model_sources=[fingerprint(HERE / name) for name in ('pair_batch.py', 'models.py', 'layers.py')],
                         training_function_sha256=hashlib.sha256(inspect.getsource(stage1_train).encode()).hexdigest())
    if lock_path.exists():
        if read_json(lock_path) != training_lock:
            raise ValueError(f'{path.name} Stage 1 training lock differs')
    else:
        save_json(lock_path, training_lock)
    stamp = fingerprint(lock_path)
    state = stage1_train(path, stamp, seed, model_args, adjacency, train_sim, graphs, index, executor)
    diffusion = walks(train_sim, cold_sim, {4, settings['target_then_morgan_propagation'],
                                           settings['p10_diffusion_backoff']})
    val_pairs = grid.pairs(index)
    s1 = stage1_scores(path, state, grid, adjacency, cold_sim, diffusion, graphs, val_pairs, executor)
    stage1_history = state['history']
    del state, train_sim
    hdn = hdn_cache(path, checkpoint, grid, graphs, val_pairs, executor)
    del graphs
    s2 = conditional_scores(train, grid, cold_sim, diffusion, hdn, settings, fusion, calibration)
    pos, codes, cold_drugs = grid.map_test(test)
    cold_max = cold_sim[0].max(1)
    g3 = cold_max < .40
    groups = np.repeat(np.where(cold_max >= .60, 'G1', np.where(g3, 'G3', 'G2')), grid.width)
    verified = archive_check(seed, test, pos, cold_drugs, groups, s2)
    print(f'{path.name} archived positive-row scores verified {verified["max_abs_delta"]}', flush=True)
    truth = np.zeros(grid.size, dtype=bool)
    truth[codes // N_CLASSES] = True
    per_pair = np.bincount(codes // N_CLASSES, minlength=grid.size)
    support = truth.reshape(grid.shape).any(1)
    train_counts = np.bincount(train.Y, minlength=N_CLASSES)
    tail = train_counts <= np.quantile(train_counts, .25)
    weights = np.vstack((np.ones(len(grid.cold)),
                         np.random.default_rng([4078, seed]).exponential(size=(REPLICATES, len(grid.cold))),
                         shared_weights[:, [shared_index[drug] for drug in grid.cold]]))
    gpu_weights = torch.as_tensor(weights, device='cuda')
    clusters = torch.arange(len(grid.cold), device='cuda').repeat_interleave(grid.width)
    torch.cuda.empty_cache()
    print(f'{path.name} ranking {grid.size:,} candidates and {len(codes):,} true pair-events', flush=True)
    binary, binary_draw = stage1_metrics(truth, s1, g3, weights, gpu_weights, clusters)
    controlled, end_to_end, joint_draw = joint_systems(s1, s2, codes, g3, tail, weights, gpu_weights, clusters)
    contrasts, shared = contrast_results(binary_draw, joint_draw)
    flatten = {key+'@'+metric: values for key, metrics in shared.items() for metric, values in metrics.items()}
    pending = draw_path.with_suffix('.pending.npz')
    np.savez_compressed(pending, **flatten)
    pending.replace(draw_path)
    packet = dict(seed=seed, inputs=run_inputs, row_index_sha256=row_hashes, grid_shape=list(grid.shape),
                  candidate_count=grid.size, candidate_encoding='cold drug, cold-head then cold-tail, known drug',
                  cold_drugs=grid.cold.tolist(), known_drugs=grid.known.tolist(), train_directed_pos=int(adjacency.sum()),
                  positive_test_rows=len(test), positive_pair_events=len(codes), positive_pairs=int(truth.sum()),
                  multilabel_pairs=int((per_pair > 1).sum()), cold_drugs_with_positive=int(support.sum()),
                  G3_cold_drugs=int(g3.sum()), G3_cold_drugs_with_positive=int((g3 & support).sum()),
                  tail_classes=(np.flatnonzero(tail)+1).tolist(), test_rows_to_grid_sha256=hash_array(pos),
                  pair_events_sha256=hash_array(codes), verified_archive_alignment=verified, stage1_history=stage1_history,
                  stage1_checkpoint=fingerprint(path / 'stage1_mixed_hard.pt'),
                  stage1_scores=fingerprint(path / 'stage1_scores.npz'), training_lock=stamp,
                  bootstrap=dict(seed=[4078, seed], replicates=REPLICATES, unit='cold drug', shared_seed=[4078, 0]),
                  stage1=binary, controlled=controlled, end_to_end=end_to_end, contrasts_pp=contrasts,
                  shared_bootstrap=fingerprint(draw_path), seconds=perf_counter()-start)
    save_json(finished, packet)
    print(f'{path.name} completed in {packet["seconds"]:.1f}s', flush=True)
    return packet, flatten


def mean_metrics(reports):
    if isinstance(reports[0], dict):
        return {key: mean_metrics([r[key] for r in reports]) for key in reports[0]}
    return float(np.mean(reports))


def run(out, smoke):
    if not torch.cuda.is_available():
        raise RuntimeError('Open-set screening requires CUDA')
    sys.path.insert(0, str(SA_DDI))
    sys.path.insert(0, str(HERE))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    import train_ddi86

    if Path(train_ddi86.__file__).resolve().parent != HERE:
        raise ImportError('Open-set screening requires the repository-local train_ddi86')
    source = SA_DDI / 'data/drugbank.tab'
    rows, _, _ = load_drug_type_data(source, SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    fusion, calibration = read_json(FUSION), read_json(CALIBRATION)
    if {key: fusion[key]['weight'] for key in ('target', 'chemical')} != {'target': .75, 'chemical': .85}:
        raise ValueError('The frozen P10 route weights differ from the specified experiment')
    p10 = ARCHIVE / 'p10-relation-transfer/seed-0/split-lock.json'
    mechanism = read_json(p10)['mechanism_files']
    channels, provenance, _ = bio2rdf(Path(mechanism[0]['path']).parent)
    if provenance['files'] != mechanism:
        raise ValueError('Bio2RDF source differs from the archived mechanism files')
    profiles = channels['bio2rdf_target']['profiles']
    del channels
    shared_drugs = sorted(set().union(*(held_drugs(seed) for seed in SEEDS)))
    shared_index = {drug: i for i, drug in enumerate(shared_drugs)}
    shared_weights = np.random.default_rng([4078, 0]).exponential(size=(REPLICATES, len(shared_drugs)))
    records, replicate_archive = {}, {}
    inputs = dict(evaluator=fingerprint(Path(__file__)), source=fingerprint(source), targets=mechanism,
                  graph=fingerprint(GRAPH_CACHE), fusion=fingerprint(FUSION), calibration=fingerprint(CALIBRATION),
                  phase2_sampler=fingerprint(HERE / 'benchmark_stage1_negatives.py'))
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        if smoke:
            smoke_metrics()
        for seed in SEEDS:
            print(f'seed-{seed} verifying frozen split', flush=True)
            train, test, grid, lock, hashes = cohort(rows, split_single_cold_drug_types, seed)
            if smoke:
                smoke_case(seed, train, test, grid, profiles, fusion, calibration, executor)
            else:
                records[str(seed)], replicate_archive[str(seed)] = evaluate_seed(
                    out, seed, train, test, grid, lock, hashes, profiles, fusion, calibration, inputs,
                    shared_weights, shared_index, executor)
    if smoke:
        return
    mean = {key: mean_metrics([packet[key] for packet in records.values()]) for key in ('stage1', 'controlled', 'end_to_end')}
    mean['contrasts_pp'] = {}
    for contrast, metrics in records[str(SEEDS[0])]['contrasts_pp'].items():
        mean['contrasts_pp'][contrast] = {}
        for metric in metrics:
            estimate = np.mean([r['contrasts_pp'][contrast][metric]['estimate'] for r in records.values()])
            samples = np.mean([a[contrast+'@'+metric] for a in replicate_archive.values()], axis=0)
            mean['contrasts_pp'][contrast][metric] = interval(estimate, samples)
    summary = dict(seeds=list(SEEDS), inputs=inputs, results={seed: dict(result, results_file=fingerprint(
        out / f'seed-{seed}' / 'results.json')) for seed, result in records.items()}, mean=mean,
        end_to_end_arms=E2E, mean_bootstrap=dict(seed=[4078, 0], replicates=REPLICATES,
                                              unit='Cold drug, sharing its weight across seeds when it recurs'),
        definitions=dict(
            labels='Deduplicated test pair-events. Unannotated pairs and events are background.',
            macro='All 86 classes including absent classes. Tail uses the training-frequency 25th percentile with ties.',
            G3='Cold drugs below 0.40 maximum Morgan similarity. G3 macro AP averages observed events.',
            micro='Exact global float32 score ranking, ties pooled at every positive score threshold.',
            recall='All directed partner-event candidates within each cold drug, with fractional boundary ties.',
            provenance='Stage 2 uses frozen checkpoint, retrieval settings and original P10 weights. '
                       'The two Route 2 gates are fixed raw linear fits. Frozen upstream P10 and Route 2 inputs '
                       'retain the historical overlap documented in the Phase 1 summary.',
        ))
    save_json(out / 'summary.json', summary)
    print(f'Saved {out / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Verify metrics and grid-aligned frozen scores in each seed')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.out.resolve(), args.smoke)


if __name__ == '__main__':
    main()

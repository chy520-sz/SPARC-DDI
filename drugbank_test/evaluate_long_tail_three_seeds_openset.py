"""Evaluate event-weighted Stage 1 and long-tail Stage 2 on the frozen full grids."""

import argparse
import hashlib
import inspect
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit, logit, softmax
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from audit_p42_repeat import read_json
from benchmark_stage1_negatives import (BATCH_SIZE, EPOCHS, GAMMA, INNER_SEED, LR, MODEL_ARGS,
                                       NEG_RATIO, WEIGHT_DECAY, NegativePools, batches, forward,
                                       hash_array, per_drug, predict, save_torch, train_pairs)
from evaluate_long_tail_three_seeds_stage2 import ROOT, summarize, write_comparison
from evaluate_open_set_screening import (CALIBRATION, FUSION, N_CLASSES, REPLICATES, SEEDS,
                                         Grid, ap_draws, archive_check, case_inputs, cohort,
                                         conditional_scores, infer_stage2, setup, walks, weighted_mean)
from evaluate_route2_f1 import save_json
from evaluate_stage1_gate import (EXPERTS, FEATURES, LINEAR, NONPARAM_LINEAR, PHASE3, OUT as PHASE5,
                                  assert_artifact, bootstrap_binary, build_streams, joint_draws,
                                  paired, phase3_cache, predict_gate)
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import GRAPH_CACHE, SA_DDI, HDN_DDI, effective_number_weights


HERE = Path(__file__).resolve().parent
OUT = ROOT / 'openset'
LOSSES = ('effective-focal', 'logit-adjusted', 'ldam-drw')
BACKBONES = ('ce', *LOSSES, 'logit-adjusted+prior', 'blend_ldam_drw', 'blend_effective_focal')
BETA, FOCAL_GAMMA = .99, 2
PARITY_ATOL = 2e-5
S1_HDN = 'S1_hdn[bce]'
S1_HYBRID = 'S1_hybrid_diff[bce]'
S1_GATE = 'S1_gate[bce]'
FOCAL_HDN = 'S1_hdn[tail_focal]'
FOCAL_HYBRID = 'S1_hybrid_diff[tail_focal]'
FOCAL_GATE = 'S1_gate[tail_focal]'
S1_CONTRASTS = ((FOCAL_HDN, S1_HDN), (FOCAL_HYBRID, S1_HYBRID), (FOCAL_GATE, S1_GATE),
                (FOCAL_GATE, NONPARAM_LINEAR), (S1_GATE, NONPARAM_LINEAR))
NONPARAM_BOTH = 'E2E_Nonparam_BothGated'
NONPARAM_REFS = (NONPARAM_BOTH, 'E2E_Nonparam_Stack_Ref', 'E2E_KNN_Ref')
CHAMPION = 'MetaStack[ce]'
COMBINED = ('MetaStack[ce]', 'MetaStack[ldam-drw]', 'MetaStack[blend_ldam_drw]', 'P10[ldam-drw]')
PARITY_JOINT = dict(zip(('P10[ce]', CHAMPION, *NONPARAM_REFS),
                        ('GateBest_P10', 'GateMultiLin_Route2', *NONPARAM_REFS)))
ARM_LAYERS = {
    'stage3a': BACKBONES,
    'stage3b': tuple(f'P10[{arm}]' for arm in BACKBONES if arm != 'blend_effective_focal'),
    'stage3c': tuple(f'MetaStack[{arm}]' for arm in BACKBONES if arm != 'blend_effective_focal'),
    'stage3d': (*(f'{FOCAL_GATE} × {arm}' for arm in COMBINED), *NONPARAM_REFS),
}


@dataclass
class Evaluation:
    grid: Grid
    events: np.ndarray
    truth: np.ndarray
    tail_truth: np.ndarray
    tail: np.ndarray
    g3: np.ndarray
    weights: np.ndarray
    gpu_weights: torch.Tensor
    clusters: torch.Tensor


def pair_weights(train, grid, adjacency):
    counts = np.bincount(train.Y, minlength=N_CLASSES)
    if (counts <= 0).any():
        raise ValueError('Effective-number weighting requires every training event class')
    class_weights, normalizer = effective_number_weights(counts, BETA)
    index = {drug: i for i, drug in enumerate(grid.known)}
    heads, tails = (train[key].map(index).to_numpy(dtype=np.int64) for key in ('ID1', 'ID2'))
    valid = heads != tails
    lookup = np.zeros_like(adjacency, dtype=float)
    np.maximum.at(lookup, (heads[valid], tails[valid]), class_weights[train.Y.to_numpy()[valid]])
    np.testing.assert_array_equal(lookup > 0, adjacency)
    pair_mean = float(lookup[adjacency].mean())
    lookup /= pair_mean
    np.testing.assert_allclose(lookup[adjacency].mean(), 1., atol=2e-14, rtol=0)
    audit = dict(class_counts=counts.tolist(), class_weights=class_weights.tolist(),
                 class_normalizer=normalizer, directed_pair_count=int(adjacency.sum()),
                 pair_normalizer=pair_mean, pair_weight_sha256=hash_array(lookup),
                 minimum=float(lookup[adjacency].min()), maximum=float(lookup.max()))
    return lookup, audit


def tail_focal_loss(logits, positive_weights):
    n = len(positive_weights)
    if logits.shape != ((1 + NEG_RATIO) * n,):
        raise ValueError('Expected grouped positives followed by two unlabeled pairs per positive')
    pos, unlabeled = logits[:n], logits[n:]
    pos_loss = positive_weights * (-pos).sigmoid().square() * F.softplus(-pos)
    unlabeled_loss = unlabeled.sigmoid().square() * F.softplus(unlabeled)
    return (pos_loss.sum() + unlabeled_loss.sum()) / logits.numel()


def focal_epoch(model, optimizer, graphs, index, pool, lookup, epoch, executor, *, smoke=False):
    model.train()
    torch.set_float32_matmul_precision('high')
    inverse = np.full(int(index.max()) + 1, -1, dtype=np.int64)
    inverse[index[:pool.n]] = np.arange(pool.n)
    order = train_pairs(pool, 'mixed_hard_bce', epoch, index, max_steps=1 if smoke else None)

    def weighted_batches():
        for head, tail, n_pos in order:
            w = lookup[inverse[head[:n_pos]], inverse[tail[:n_pos]]]
            if (w <= 0).any():
                raise ValueError('The locked sampler returned a positive without a pair weight')
            yield head, tail, w.astype(np.float32)

    total = torch.zeros((), device='cuda')
    samples, steps = 0, 0
    for batch, w in batches(graphs, weighted_batches(), executor):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = forward(model, batch).float()
        loss = tail_focal_loss(logits, torch.as_tensor(w, device='cuda'))
        loss.backward()
        if smoke:
            grad = torch.linalg.vector_norm(model.KGE.rel_emb.weight.grad).item()
            if not np.isfinite(grad) or not 1e-8 < grad < 1e3:
                raise ValueError(f'Invalid tail-focal existence-head gradient norm {grad}')
        optimizer.step()
        total += loss.detach() * logits.numel()
        samples += logits.numel()
        steps += 1
    loss = float(total) / samples
    expected = min(pool.positive.size, BATCH_SIZE // (1 + NEG_RATIO)) if smoke else pool.positive.size
    if not np.isfinite(loss) or samples != expected * (1 + NEG_RATIO):
        raise ValueError('Nonfinite loss or unmatched sampling exposure')
    return dict(loss=loss, samples=samples, batches=steps, **({'gradient_norm': grad} if smoke else {}))


def tail_focal_model(folder, seed, train, grid, adjacency, train_sim, graphs, index, phase3, executor, smoke):
    lookup, audit = pair_weights(train, grid, adjacency)
    args = dict(MODEL_ARGS, in_features=66)
    baseline_path = PHASE3 / folder.name / 'stage1-training-lock.json'
    assert_artifact(baseline_path, phase3['training_lock'])
    baseline = read_json(baseline_path)
    config = dict(model_args=args, epochs=EPOCHS, seed=seed, negative_rng=list(INNER_SEED),
                  lr=LR, weight_decay=WEIGHT_DECAY, gamma=GAMMA, neg_ratio=NEG_RATIO, batch_size=BATCH_SIZE)
    if (any(baseline[key] != value for key, value in config.items()) or graphs.features.shape[1] != 66
            or baseline['adjacency_sha256'] != hash_array(adjacency)):
        raise ValueError('Training recipe or adjacency differs from Phase 3')
    assert_artifact(HERE / 'benchmark_stage1_negatives.py', baseline['sampler'])
    implementation = (pair_weights, tail_focal_loss, focal_epoch, tail_focal_model)
    source_hash = hashlib.sha256(''.join(map(inspect.getsource, implementation)).encode()).hexdigest()
    lock = dict(**config, phase3_training_lock=fingerprint(baseline_path), weighting=audit,
                objective=dict(beta=BETA, gamma=FOCAL_GAMMA, positive_pair_reduction='max',
                               pair_normalization='mean 1', negative_weight=1),
                training_function_sha256=source_hash)
    checkpoint = folder / 'stage1_tail_focal.pt'
    state = None
    if not smoke:
        lock_path = folder / 'stage1_tail_focal_training.json'
        if lock_path.exists() and read_json(lock_path) != lock:
            raise ValueError(f'{folder.name} Stage 1 tail-focal training lock changed')
        save_json(lock_path, lock)
        stamp = fingerprint(lock_path)
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if (state['training_lock_sha256'] != stamp['sha256'] or state['model_args'] != args
                    or [r['epoch'] for r in state['history']] != list(range(1, state['epoch']+1))
                    or not 1 <= state['epoch'] <= EPOCHS):
                raise ValueError(f'{folder.name} Stage 1 tail-focal checkpoint differs from its lock')
            if state['epoch'] == EPOCHS:
                return state, stamp
    pool = NegativePools(adjacency, *train_sim)
    torch.manual_seed(seed)
    model = HDN_DDI(**args).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=GAMMA)
    history = [] if state is None else state['history']
    if state is not None:
        if state['negative_pools'] != pool.audit:
            raise ValueError('Resumed mixed-hard negative pools differ')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
    for epoch in range(len(history)+1, (1 if smoke else EPOCHS)+1):
        start = perf_counter()
        torch.manual_seed(seed + epoch)
        lr = optimizer.param_groups[0]['lr']
        stats = focal_epoch(model, optimizer, graphs, index, pool, lookup, epoch, executor, smoke=smoke)
        scheduler.step()
        history.append(dict(epoch=epoch, lr=lr, seconds=perf_counter()-start, **stats))
        if not smoke:
            save_torch(checkpoint, dict(training_lock_sha256=stamp['sha256'], model_args=args, epoch=epoch,
                                       model=model.state_dict(), optimizer=optimizer.state_dict(),
                                       scheduler=scheduler.state_dict(), history=history, negative_pools=pool.audit))
        print(f"{folder.name} tail-focal epoch {epoch}/{EPOCHS}, loss {stats['loss']:.5f}, "
              f"{history[-1]['seconds']:.1f}s" + (f", grad {stats['gradient_norm']:.4g}" if smoke else ''), flush=True)
    if smoke:
        return None, None
    return torch.load(checkpoint, map_location='cpu', weights_only=True), stamp


def focal_scores(folder, state, grid, adjacency, graphs, pairs, executor):
    path = folder / 'stage1_tail_focal_scores.npz'
    manifest = path.with_suffix('.json')
    density = int(adjacency.sum()) / (len(grid.known) * (len(grid.known)-1))
    shift = logit(density) - logit(1 / (1 + NEG_RATIO))
    locks = dict(checkpoint=fingerprint(folder / 'stage1_tail_focal.pt'),
                 known_sha256=hash_array(grid.known), cold_sha256=hash_array(grid.cold),
                 density=density, prior_shift=shift, scoring='CUDA FP32')
    if not manifest.exists():
        model = HDN_DDI(**state['model_args']).cuda()
        model.load_state_dict(state['model'])
        print(f'{folder.name} Stage 1 tail-focal FP32 inference over {grid.size:,} pairs', flush=True)
        logits = predict(model, graphs, pairs, executor)
        pending = path.with_suffix('.pending.npz')
        np.savez_compressed(pending, logits=logits, S1_hdn=expit(logits.astype(float)+shift).astype(np.float32),
                            known_drugs=grid.known, cold_drugs=grid.cold, prior_shift=shift)
        pending.replace(path)
        save_json(manifest, dict(inputs=locks, scores=fingerprint(path)))
    archived = read_json(manifest)
    if archived['inputs'] != locks:
        raise ValueError(f'{folder.name} tail-focal score inputs changed')
    assert_artifact(path, archived['scores'])
    with np.load(path) as source:
        np.testing.assert_array_equal(source['known_drugs'], grid.known)
        np.testing.assert_array_equal(source['cold_drugs'], grid.cold)
        np.testing.assert_array_equal(source['prior_shift'], shift)
        logits = source['logits']
        if logits.shape != (grid.size,) or logits.dtype != np.float32 or not np.isfinite(logits).all():
            raise ValueError('Invalid full-grid tail-focal logits')
        p = expit(logits.astype(float)+shift)
        np.testing.assert_array_equal(p.astype(np.float32), source['S1_hdn'])
    return p, archived


def positive_row_parity(p, run, test, positions, mask):
    scores = Path(run['files']['test-scores.npz']['path'])
    assert_artifact(scores, run['files']['test-scores.npz'])
    with np.load(scores) as data:
        np.testing.assert_array_equal(data['row'], test.index)
        np.testing.assert_array_equal(data['y'], test.Y)
        expected = data['p'][mask]
    live = p[positions[mask]]
    np.testing.assert_allclose(live, expected, atol=PARITY_ATOL, rtol=0,
                               err_msg=f'Positive-row parity for {scores.parent}')
    return dict(rows=len(expected), max_abs_error=float(np.abs(live-expected).max()), archive=fingerprint(scores))


def stage2_cache(folder, arm, run, grid, graphs, pairs, graph, test, positions, executor, smoke):
    path = folder / f's2_{arm}.npy'
    manifest = path.with_suffix('.json')
    checkpoint = Path(run['files']['best.pt']['path'])
    assert_artifact(checkpoint, run['files']['best.pt'])
    locks = dict(checkpoint=run['files']['best.pt'], graph=graph, known_sha256=hash_array(grid.known),
                 cold_sha256=hash_array(grid.cold), precision='CUDA FP32', batch_size=BATCH_SIZE,
                 inference_sha256=hashlib.sha256(inspect.getsource(infer_stage2).encode()).hexdigest())
    if smoke:
        n = 4 * grid.width
        p = infer_stage2(checkpoint, graphs, tuple(a[:n] for a in pairs), executor)
        return None, positive_row_parity(p, run, test, positions, positions < n)
    if not manifest.exists():
        print(f'{folder.name} Stage 2 FP32 inference for {arm} over {grid.size:,} pairs', flush=True)
        p = infer_stage2(checkpoint, graphs, pairs, executor)
        parity = positive_row_parity(p, run, test, positions, slice(None))
        pending = path.with_suffix('.pending.npy')
        np.save(pending, p, allow_pickle=False)
        del p
        pending.replace(path)
        save_json(manifest, dict(inputs=locks, scores=fingerprint(path), parity=parity))
    cached = read_json(manifest)
    if cached['inputs'] != locks:
        raise ValueError(f'{path} inference inputs changed')
    assert_artifact(path, cached['scores'])
    p = np.load(path, mmap_mode='r')
    if p.dtype != np.float32 or p.shape != (grid.size, N_CLASSES):
        raise ValueError(f'Invalid Stage 2 grid at {path}')
    parity = positive_row_parity(p, run, test, positions, slice(None))
    if cached['parity'] != parity:
        raise ValueError(f'{path} parity differs from its lock')
    print(f'{folder.name} {arm} positive-row max error {parity["max_abs_error"]:.3g}', flush=True)
    return p, cached


def make_backbone(name, raw, counts, blends):
    if name in raw:
        return raw[name]
    if name == 'logit-adjusted+prior':
        original = raw['logit-adjusted']
        prior = .5 * np.log(counts / counts.sum())
        result = np.empty(original.shape, dtype=np.float32)
        for first in range(0, len(original), 16384):
            block = slice(first, first+16384)
            result[block] = softmax(np.log(original[block].astype(float)+1e-12)+prior, axis=1)
        return result
    arm = {'blend_ldam_drw': 'ldam-drw', 'blend_effective_focal': 'effective-focal'}[name]
    weight = blends[name]['selected']['weight']
    if not 0 <= weight <= 1:
        raise ValueError('Invalid archived validation blend weight')
    result = np.empty(raw['ce'].shape, dtype=np.float32)
    for first in range(0, len(result), 16384):
        block = slice(first, first+16384)
        result[block] = (1-weight)*raw['ce'][block] + weight*raw[arm][block]
    return result


def grid_conditionals(train, grid, cold_sim, diffusion, hdn, settings, fusion, calibration, arms):
    """Keep only the requested full grids, sharing the archived 8-drug blocking arithmetic."""
    result = {name: np.empty(hdn.shape, dtype=np.float32) for name in arms}
    for first in range(0, len(grid.cold), 32):
        subset = slice(first, first+32)
        pair_subset = slice(first * grid.width, (first+32) * grid.width)
        block_grid = Grid(grid.known, grid.cold[subset])
        block = conditional_scores(train, block_grid, tuple(s[subset] for s in cold_sim),
                                   {k: v[subset] for k, v in diffusion.items()}, hdn[pair_subset],
                                   settings, fusion, calibration)
        for name, values in result.items():
            values[pair_subset] = block[name]
        del block
    return result


def tail_labels(events, tail, size):
    truth, tail_truth = (np.zeros(size, dtype=bool) for _ in range(2))
    pair, label = np.divmod(events, N_CLASSES)
    truth[pair] = True
    tail_truth[pair[tail[label]]] = True
    return truth, tail_truth


def tail_binary_metrics(score, truth, tail_truth, width, weights, gpu_weights, clusters):
    eligible = ~truth | tail_truth
    y = tail_truth[eligible]
    positions = torch.as_tensor(np.flatnonzero(y), device='cuda')
    keep = torch.as_tensor(eligible, device='cuda')
    ap, exact = ap_draws(torch.as_tensor(score[eligible], device='cuda'), positions,
                         clusters[keep], gpu_weights, check=True)
    recalls = np.full(weights.shape[1], np.nan)
    for drug, labels in enumerate(tail_truth.reshape(-1, width)):
        if labels.any():
            sl = slice(drug * width, (drug+1) * width)
            keep = eligible[sl]
            recalls[drug] = per_drug(labels[keep][None], score[sl][keep], recall_ks=(100,))[0, 1]
    recall = weighted_mean(recalls, weights)
    return (dict(tail_pair_global_aupr=exact, tail_pair_recall_at_100=float(recall[0])),
            dict(tail_pair_global_aupr=ap, tail_pair_recall_at_100=recall))


def verify_metrics(actual, expected, label):
    error = max(abs(actual[key]-value) for key, value in expected.items())
    if error >= 1e-6:
        raise ValueError(f'{label} Phase 5 reference error {error:.3g} exceeds 1e-6')
    return error


def score_stage1(streams, fixed, focal, calibration, context, phase5):
    grid = context.grid
    pos = np.arange(grid.size)
    fit = calibration['fits']
    bce_gate = predict_gate(streams, pos, fit[LINEAR])[0].astype(np.float32)
    pure_gate = predict_gate(streams, pos, fit[NONPARAM_LINEAR])[0].astype(np.float32)
    scores = {name: fixed[name] for name in ('S1_partner_prior', 'S1_knn', 'S1_diff')}
    scores.update({NONPARAM_LINEAR: pure_gate, S1_HDN: fixed['S1_hdn'],
                   S1_HYBRID: fixed['S1_hybrid_diff'], S1_GATE: bce_gate})
    if focal is not None:
        experts, features = streams.experts.copy(), streams.features.copy()
        experts[:, EXPERTS.index('S1_hdn')] = focal
        features[:, FEATURES.index('diff_hdn_abs_gap')] = np.abs(streams.fixed['S1_diff']-focal)
        modified = replace(streams, experts=experts, features=features)
        gate = predict_gate(modified, pos, fit[LINEAR])[0].astype(np.float32)
        scores.update({FOCAL_HDN: focal.astype(np.float32),
                       FOCAL_HYBRID: (.75*streams.fixed['S1_diff']+.25*focal).astype(np.float32),
                       FOCAL_GATE: gate})
    point, draws = bootstrap_binary(context.truth, scores, streams.g3, context.weights,
                                    context.gpu_weights, context.clusters)
    archived = phase5['stage1']
    refs = {S1_HDN: 'S1_hdn', S1_HYBRID: 'S1_hybrid_diff', S1_GATE: LINEAR, NONPARAM_LINEAR: NONPARAM_LINEAR,
            'S1_knn': 'S1_knn', 'S1_diff': 'S1_diff'}
    parity = {name: verify_metrics(point[name], archived[ref], name) for name, ref in refs.items()}
    for name, p in scores.items():
        values, samples = tail_binary_metrics(p, context.truth, context.tail_truth, grid.width,
                                              context.weights, context.gpu_weights, context.clusters)
        point[name].update(values)
        draws[name].update(samples)
    return scores, point, draws, parity


def evaluate_joint(seed, train, cold_sim, diffusion, raw, settings, fusion, calibration, phase5,
                   stage1, context, counts, blends, ce_conditional, smoke):
    point, draws = {}, {}
    grid = context.grid

    def rank(name, existence, conditional):
        print(f'seed-{seed} joint {name}', flush=True)
        probability = stage1[existence][:, None] * conditional
        point[name], draws[name] = joint_draws(probability, context.events, context.clusters,
                                               context.g3, context.tail, context.weights, context.gpu_weights)

    rank(NONPARAM_BOTH, NONPARAM_LINEAR, ce_conditional['S2_nonparam_stack'])
    rank('E2E_Nonparam_Stack_Ref', 'S1_diff', ce_conditional.pop('S2_nonparam_stack'))
    rank('E2E_KNN_Ref', 'S1_knn', ce_conditional.pop('S2_knn'))
    for arm in ('ce',) if smoke else BACKBONES:
        hdn = make_backbone(arm, raw, counts, blends)
        if not smoke:
            rank(arm, S1_GATE, hdn)
        if arm == 'blend_effective_focal':
            continue
        conditional = ce_conditional if arm == 'ce' else grid_conditionals(
            train, grid, cold_sim, diffusion, hdn, settings, fusion, calibration, ('S2_p10', 'S2_meta_stack'))
        for label, channel in (('P10', 'S2_p10'), ('MetaStack', 'S2_meta_stack')):
            name = f'{label}[{arm}]'
            values = conditional.pop(channel)
            rank(name, S1_GATE, values)
            if not smoke and name in COMBINED:
                rank(f'{FOCAL_GATE} × {name}', FOCAL_GATE, values)
            del values
        del hdn, conditional
    parity = {name: verify_metrics(point[name], phase5['joint'][ref], name)
              for name, ref in PARITY_JOINT.items()}
    return point, draws, parity


def build_comparisons(binary, binary_draws, joint, joint_boot, draws):
    layers, shared = {}, {}
    for layer, arms in {'stage1': tuple(binary), **ARM_LAYERS}.items():
        points, boot = (binary, binary_draws) if layer == 'stage1' else (joint, joint_boot)
        entries = layers[layer] = {}
        for arm in arms:
            if layer == 'stage1':
                refs = [ref for name, ref in S1_CONTRASTS if name == arm]
            elif layer == 'stage3a':
                refs = ['ce']
            elif layer == 'stage3b':
                refs = ['P10[ce]', NONPARAM_BOTH, CHAMPION]
            elif layer == 'stage3c':
                refs = [NONPARAM_BOTH, CHAMPION]
            else:
                refs = [NONPARAM_BOTH, CHAMPION]
                if arm.startswith(FOCAL_GATE):
                    refs.append(arm.split(' × ', 1)[1])
            comparisons = {}
            for ref in dict.fromkeys(r for r in refs if r != arm):
                comparisons[ref], samples = paired(boot[arm], boot[ref], draws)
                shared.update({f'{layer}/{arm}/{ref}/{key}': v for key, v in samples.items()})
            entries[arm] = dict(metrics=points[arm], paired_differences=comparisons)
    return layers, shared


def smoke_math():
    weights = torch.tensor([.2, 1.8], dtype=torch.float64, device='cuda')
    logits = torch.tensor([-100., .4, -.3, .7, 1.5, 100.], dtype=torch.float64, device='cuda', requires_grad=True)
    targets = torch.tensor([1., 1., 0., 0., 0., 0.], dtype=logits.dtype, device='cuda')
    reference = (torch.cat((weights, torch.ones_like(logits[2:]))) * (targets-logits.sigmoid()).square()
                 * F.binary_cross_entropy_with_logits(logits, targets, reduction='none')).mean()
    loss = tail_focal_loss(logits, weights)
    torch.testing.assert_close(loss, reference)
    (gradient,) = torch.autograd.grad(loss, logits)
    assert torch.isfinite(gradient).all() and (gradient[:2] < 0).all() and (gradient[2:] > 0).all()
    events = np.array([0, 1, N_CLASSES+1, 239*N_CLASSES])
    tail = np.arange(N_CLASSES) == 0
    truth, tail_truth = tail_labels(events, tail, 240)
    scores = np.r_[np.arange(120)[::-1], np.arange(120)[::-1]].astype(float)
    weights = np.array([[1., 1.], [.5, 2.]])
    clusters = torch.arange(2, device='cuda').repeat_interleave(120)
    result, draws = tail_binary_metrics(scores, truth, tail_truth, 120, weights,
                                        torch.as_tensor(weights, device='cuda'), clusters)
    keep = ~truth | tail_truth
    np.testing.assert_allclose(result['tail_pair_recall_at_100'], .5, atol=1e-12, rtol=0)
    for i, w in enumerate(weights):
        ap = average_precision_score(tail_truth[keep], scores[keep], sample_weight=np.repeat(w, 120)[keep])
        np.testing.assert_allclose(draws['tail_pair_global_aupr'][i], ap, atol=1e-12, rtol=0)
    print('Tail-focal loss, finite signed gradients, mixed-label tail pairs and weighted AP passed', flush=True)


def evaluate_seed(seed, case, folder, inputs, phase3, phase5, wave_a, profiles, fusion, condition,
                  calibration, shared_weights, shared_index, executor, smoke):
    start = perf_counter()
    train, test, grid, split, hashes = case
    _, protocol, settings = case_inputs(seed)
    assert_artifact(protocol, phase3['inputs']['baseline'])
    if wave_a['split'] != split or wave_a['row_index_sha256'] != hashes:
        raise ValueError(f'Seed {seed} Wave A split differs')
    run_inputs = dict(**inputs, split=split, wave_a_seed=wave_a['results_file'],
                      phase5_seed=phase5['artifact'], phase3_seed=phase3['results_file'])
    result_file = folder / 'results.json'
    if not smoke and result_file.exists():
        saved = read_json(result_file)
        if saved['inputs'] == run_inputs:
            for artifact in saved['artifacts'].values():
                assert_artifact(Path(artifact['path']), artifact)
            with np.load(saved['artifacts']['shared_bootstrap']['path']) as z:
                print(f'seed-{seed} verified completed Wave B', flush=True)
                return saved, {name: z[name] for name in z.files}
    if not smoke:
        folder.mkdir(parents=True, exist_ok=True)
    graphs, index, adjacency, train_sim, cold_sim = setup(train, grid, profiles)
    fixed, bce, ce, base_artifacts = phase3_cache(seed, grid, adjacency, phase3, split, hashes)
    diffusion = walks(train_sim, cold_sim, {4, settings['target_then_morgan_propagation'],
                                           settings['p10_diffusion_backoff']})
    streams = build_streams(grid, adjacency, cold_sim, diffusion, bce)
    for name, p in fixed.items():
        np.testing.assert_allclose(streams.fixed[name], p, atol=1e-6, rtol=0, err_msg=name)
    pairs = grid.pairs(index)
    state, train_lock, focal, focal_cache = None, None, None, None
    if not smoke or seed == SEEDS[0]:
        state, train_lock = tail_focal_model(folder, seed, train, grid, adjacency, train_sim,
                                             graphs, index, phase3, executor, smoke)
    history = None
    if not smoke:
        focal, focal_cache = focal_scores(folder, state, grid, adjacency, graphs, pairs, executor)
        history = state['history']
    del state, train_sim
    positions, events, cold_drugs = grid.map_test(test)
    if (hash_array(events) != phase3['pair_events_sha256']
            or hash_array(positions) != phase3['test_rows_to_grid_sha256']):
        raise ValueError(f'Seed {seed} full-grid truth differs')
    raw, replay = dict(ce=ce), {}
    for arm in LOSSES:
        raw[arm], replay[arm] = stage2_cache(folder, arm, wave_a['runs'][arm], grid, graphs, pairs,
                                             inputs['graph'], test, positions, executor, smoke)
    del graphs, pairs
    ce_parity = positive_row_parity(ce, wave_a['runs']['ce'], test, positions, slice(None))
    ce_arms = ('S2_knn', 'S2_p10_lookup', 'S2_p10_diff', 'S2_p10', 'S2_meta_stack', 'S2_nonparam_stack')
    ce_conditional = grid_conditionals(train, grid, cold_sim, diffusion, ce, settings, fusion, condition, ce_arms)
    groups = np.repeat(np.where(cold_sim[0].max(1) >= .60, 'G1', np.where(streams.g3, 'G3', 'G2')), grid.width)
    alignment = archive_check(seed, test, positions, cold_drugs, groups, dict(ce_conditional, S2_hdn=ce))
    if alignment != phase3['verified_archive_alignment']:
        raise ValueError(f'Seed {seed} CE archive replay differs from Phase 3')
    del ce_conditional['S2_p10_lookup'], ce_conditional['S2_p10_diff']
    draws = 4 if smoke else REPLICATES
    weights = np.vstack((np.ones(len(grid.cold)),
                         np.random.default_rng([4078, seed]).exponential(size=(draws, len(grid.cold))),
                         shared_weights[:draws, [shared_index[d] for d in grid.cold]]))
    counts = np.bincount(train.Y, minlength=N_CLASSES)
    tail = counts <= np.quantile(counts, .25)
    np.testing.assert_array_equal(np.flatnonzero(tail)+1, phase3['tail_classes'])
    truth, tail_truth = tail_labels(events, tail, grid.size)
    context = Evaluation(grid, events, truth, tail_truth, tail, streams.g3, weights,
                         torch.as_tensor(weights, device='cuda'),
                         torch.arange(len(grid.cold), device='cuda').repeat_interleave(grid.width))
    print(f'seed-{seed} binary ranking over {grid.size:,} directed pairs', flush=True)
    stage1, binary, binary_draws, binary_parity = score_stage1(streams, fixed, focal, calibration, context, phase5)
    del streams
    joint, joint_boot, joint_parity = evaluate_joint(seed, train, cold_sim, diffusion, raw, settings, fusion, condition,
                                                   phase5, stage1, context, counts, wave_a['blends'],
                                                   ce_conditional, smoke)
    print(f'seed-{seed} Phase 5 parity passed, max binary {max(binary_parity.values()):.3g}, '
          f'max joint {max(joint_parity.values()):.3g}', flush=True)
    if smoke:
        print(f'seed-{seed} Stage 2 smoke positive-row errors '
              f'{ {name: p["max_abs_error"] for name, p in replay.items()} }', flush=True)
        return None, None
    layers, shared = build_comparisons(binary, binary_draws, joint, joint_boot, draws)
    pending, saved = folder / 'shared-bootstrap.pending.npz', folder / 'shared-bootstrap.npz'
    np.savez_compressed(pending, **shared)
    pending.replace(saved)
    artifacts = dict(shared_bootstrap=fingerprint(saved), stage1_checkpoint=focal_cache['inputs']['checkpoint'],
                     stage1_scores=focal_cache['scores'], stage1_training=train_lock,
                     stage1_score_lock=fingerprint(folder / 'stage1_tail_focal_scores.json'))
    for arm, evidence in replay.items():
        artifacts[f'stage2_{arm}'] = evidence['scores']
        artifacts[f'stage2_{arm}_lock'] = fingerprint(folder / f's2_{arm}.json')
    report = dict(seed=seed, inputs=run_inputs, artifacts=artifacts, phase3_caches=base_artifacts,
                  rows=grid.size, grid_shape=list(grid.shape), true_pair_events=len(events),
                  positive_pairs=int(truth.sum()), tail_positive_pairs=int(tail_truth.sum()),
                  tail_classes=(np.flatnonzero(tail)+1).tolist(), stage1_history=history,
                  stage1_prior_shift=focal_cache['inputs']['prior_shift'], phase5_binary_error=binary_parity,
                  phase5_joint_error=joint_parity, stage2_parity=dict(ce=ce_parity, **{k: r['parity'] for k, r in replay.items()}),
                  frozen_ce_alignment=alignment,
                  blends={k: wave_a['blends'][k]['selected'] for k in ('blend_ldam_drw', 'blend_effective_focal')},
                  layers=layers, seconds=perf_counter()-start)
    save_json(result_file, report)
    return report, shared


def run(out, smoke):
    if not torch.cuda.is_available():
        raise RuntimeError('Wave B requires CUDA for training and the locked bootstrap')
    sys.path.insert(0, str(SA_DDI))
    sys.path.insert(0, str(HERE))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    import train_ddi86

    if Path(train_ddi86.__file__).resolve().parent != HERE:
        raise ImportError('Expected the repository-local train_ddi86')
    start = perf_counter()
    p3_path, p5_path, a_path = (PHASE3 / 'summary.json', PHASE5 / 'summary.json', ROOT / 'stage2/summary.json')
    p3, p5, wave_a = map(read_json, (p3_path, p5_path, a_path))
    for archive in (p3, p5, wave_a):
        if archive['seeds'] != list(SEEDS):
            raise ValueError('The archived cohort seeds differ from Wave B')
    gate_path = PHASE5 / 'calibration.json'
    calibration = read_json(gate_path)
    if set(calibration['winners'].values()) != {LINEAR, NONPARAM_LINEAR} or p5['winners'] != calibration['winners']:
        raise ValueError('The Phase 5 locked gates differ from the specified models')
    source = assert_artifact(SA_DDI / 'data/drugbank.tab', p3['inputs']['source'])
    graph = assert_artifact(GRAPH_CACHE, p3['inputs']['graph'])
    inputs = dict(evaluator=fingerprint(Path(__file__)), source=source, graph=graph,
                  phase3=fingerprint(p3_path), phase5=fingerprint(p5_path), wave_a=fingerprint(a_path),
                  fusion=assert_artifact(FUSION, p3['inputs']['fusion']),
                  conditional=assert_artifact(CALIBRATION, p3['inputs']['calibration']),
                  gate=assert_artifact(gate_path, p5['calibration']))
    mechanism = p3['inputs']['targets']
    channels, provenance, _ = bio2rdf(Path(mechanism[0]['path']).parent)
    if provenance['files'] != mechanism:
        raise ValueError('Bio2RDF files differ from the frozen experiment')
    profiles = channels['bio2rdf_target']['profiles']
    rows, _, _ = load_drug_type_data(Path(source['path']), SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    cases = {seed: cohort(rows, split_single_cold_drug_types, seed) for seed in SEEDS}
    del rows
    drugs = sorted({drug for _, _, grid, _, _ in cases.values() for drug in grid.cold})
    shared_index = {d: i for i, d in enumerate(drugs)}
    shared_weights = np.random.default_rng([4078, 0]).exponential(size=(REPLICATES, len(drugs)))
    fusion, condition = read_json(FUSION), read_json(CALIBRATION)
    results, replicate_archive = {}, {}
    if smoke:
        smoke_math()
    with ThreadPoolExecutor(max_workers=1) as executor:
        for seed in SEEDS:
            name, key = f'seed-{seed}', str(seed)
            phase5_seed, stage2_seed = p5['results'][key], wave_a['results'][key]
            for src, record, field in ((PHASE5, phase5_seed, 'artifact'), (ROOT/'stage2', stage2_seed, 'results_file')):
                path = src / name / 'results.json'
                assert_artifact(path, record[field])
                if read_json(path) != {k: v for k, v in record.items() if k != field}:
                    raise ValueError(f'{path} differs from its archived summary entry')
            report, shared = evaluate_seed(seed, cases[seed], out/name, inputs, p3['results'][key],
                                           phase5_seed, stage2_seed, profiles, fusion, condition, calibration,
                                           shared_weights, shared_index, executor, smoke)
            if not smoke:
                results[seed] = dict(report, results_file=fingerprint(out/name/'results.json'))
                replicate_archive[seed] = shared
    if smoke:
        print('Wave B smoke passed on all three frozen grids', flush=True)
        return
    mean = summarize(results, replicate_archive)
    table = out / 'comparison.csv'
    write_comparison(table, results, mean)
    packet = dict(seeds=list(SEEDS), inputs=inputs, results=results, mean=mean, comparison=fingerprint(table),
                  bootstrap=dict(replicates=REPLICATES, per_seed_rng=[4078, 'seed'], mean_rng=[4078, 0],
                                 unit='cold drug, with shared weights for recurring drugs', drugs=len(drugs)),
                  tail_binary_definition='Pairs with at least one observed tail event vs unlabeled background. '
                                         'Observed non-tail-only pairs are excluded. Recall averages eligible cold drugs.',
                  calibration_note='Analytical prior shift used as a score transform for both objectives. '
                                   'The Phase 5 gate coefficients are frozen.',
                  seconds=perf_counter()-start)
    save_json(out / 'summary.json', packet)
    print(f'Wrote {out / "summary.json"} and {table}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.out.resolve(), args.smoke)


if __name__ == '__main__':
    main()

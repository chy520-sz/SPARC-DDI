"""Benchmark Stage 1 existence detection on a seed-42 training-only inner cold split."""

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import DataStructs
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids
from audit_p42_repeat import read_json
from audit_p83_label_transfer import mechanism_matrix
from nonparametric_ddi86 import GRAPH_K, WALK_DECAY, normalize, top_weights
from p1_group_metrics import interval
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import GRAPH_CACHE, SA_DDI, CollateDrugPairs, HDN_DDI, load_graphs, write_json


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / 'save/ddi86'
OUTPUT = ARCHIVE / 'stage1-neg-benchmark'
SEED = 42
INNER_SEED = (202604, SEED)
MODEL_ARGS = dict(rel_total=1, in_features=55, hidd_dim=128, kge_dim=128, heads_out_feat_params=[64]*6,
                  blocks_params=[2]*6, inter_self_loops=False, reuse_self_loops=True)
STRATEGIES = ('uniform_bce', 'corrupt_deg_bce', 'reliable_neg_bce', 'mixed_hard_bce', 'nnpu_uniform')
EPOCHS, BATCH_SIZE, NEG_RATIO = 12, 512, 2
EVAL_EPOCHS = (4, 8, 10, 12)
LR, WEIGHT_DECAY, GAMMA = 1e-3, 5e-4, .95
KS, HOPS, RECALL_KS = (5, 10, 20), (2, 4), (50, 100, 200)
BLEND_GRID = (0., .25, .5, .75)
BOOTSTRAP = 1000
NNPU_TEMPERATURE = 8.


def hash_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@dataclass
class InnerSplit:
    known: np.ndarray
    cold: np.ndarray
    adjacency: np.ndarray
    labels: np.ndarray
    audit: dict


def inner_split():
    sys.path.insert(0, str(SA_DDI))
    sys.path.insert(0, str(HERE))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    import train_ddi86

    if Path(train_ddi86.__file__).resolve().parent != HERE:
        raise ImportError('Expected the repository-local train_ddi86')
    tab = SA_DDI / 'data/drugbank.tab'
    rows, _, _ = load_drug_type_data(tab, SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    split_path, = (ARCHIVE / 'frozen-three-seeds/seed-42/hdn').glob('run-*/seed-42/split.json')
    lock = read_json(split_path)
    parts, original = split_single_cold_drug_types(rows, SEED)
    names = ('train', 'validation', 'test')
    hashes = {name: hash_array(part.index.to_numpy(dtype='<i8')) for name, part in zip(names, parts)}
    sizes = {name: len(part) for name, part in zip(names, parts)}
    if dict(**original, row_index_sha256=hashes, split_sizes=sizes) != lock:
        raise ValueError('Seed-42 split does not match its archived lock')
    train = parts[0]
    # Only outer-training rows and the lock's held-out IDs cross this boundary.
    del parts, rows
    drugs = np.asarray(sorted(drug_ids(train)))
    cold = np.sort(np.random.default_rng(INNER_SEED).choice(drugs, round(.15 * len(drugs)), replace=False))
    known = np.setdiff1d(drugs, cold)
    if len(train) != 115613 or len(drugs) != 1509:
        raise ValueError('Unexpected outer training rows or drug count')
    if np.intersect1d(known, cold).size or set(drugs) & set(lock['held_out_drug_ids']):
        raise ValueError('An inner drug partition overlaps a forbidden drug set')
    positives = train[['ID1', 'ID2']].drop_duplicates()
    positives = positives.loc[positives.ID1.ne(positives.ID2)]
    ids = dict(zip(np.r_[known, cold], range(len(drugs))))
    h, t = (positives[key].map(ids).to_numpy(dtype=np.int64) for key in ('ID1', 'ID2'))
    n, c = len(known), len(cold)
    adjacency = np.zeros((n, n), dtype=bool)
    labels = np.zeros((c, 2, n), dtype=bool)
    train_edges, head_cold, tail_cold = (h < n) & (t < n), (h >= n) & (t < n), (t >= n) & (h < n)
    adjacency[h[train_edges], t[train_edges]] = True
    labels[h[head_cold]-n, 0, t[head_cold]] = True
    labels[t[tail_cold]-n, 1, h[tail_cold]] = True
    np.testing.assert_equal(adjacency.sum(), train_edges.sum())
    np.testing.assert_equal(labels.sum(), head_cold.sum() + tail_cold.sum())
    if adjacency.diagonal().any() or labels.shape != (c, 2, n):
        raise ValueError('Invalid directed inner split')
    audit = dict(outer_split=fingerprint(split_path), source=fingerprint(tab), row_index_sha256=hashes,
                 outer_training_rows=len(train), outer_training_drugs=len(drugs), inner_split_rng=INNER_SEED,
                 known_drugs=known.tolist(), cold_drugs=cold.tolist(), outer_test_drug_overlap=0,
                 train_directed_pairs=int(adjacency.sum()), train_pair_bitmap_sha256=hash_array(adjacency),
                 validation_directed_pairs=int(labels.sum()), validation_pool_size=int(labels.size),
                 validation_label_bitmap_sha256=hash_array(labels), two_cold_pairs_excluded=int((~(train_edges |
                     head_cold | tail_cold)).sum()), cold_drugs_with_positives=int(labels.any(axis=(1, 2)).sum()))
    return InnerSplit(known, cold, adjacency, labels, audit)


def similarities(split):
    mechanism = read_json(ARCHIVE / 'p10-relation-transfer/seed-0/split-lock.json')['mechanism_files']
    channels, source, _ = bio2rdf(Path(mechanism[0]['path']).parent)
    if source['files'] != mechanism:
        raise ValueError('Bio2RDF files differ from the frozen annotation source')
    permitted = np.r_[split.known, split.cold]
    profile = channels['bio2rdf_target']['profiles']
    profile = {drug: profile[drug] for drug in permitted if drug in profile}
    fps, _ = chemistry(set(permitted))
    reference = [fps[d] for d in split.known]
    morgan = np.asarray([DataStructs.BulkTanimotoSimilarity(fps[drug], reference) for drug in permitted])
    target = np.nan_to_num(mechanism_matrix(permitted, split.known, profile)[0])
    n = len(split.known)
    return (morgan[:n], target[:n]), (morgan[n:], target[n:]), source['files']


class NegativePools:
    def __init__(self, adjacency, morgan, target):
        self.adjacency = adjacency
        self.n = len(adjacency)
        self.positive = np.flatnonzero(adjacency)
        allowed = ~adjacency.copy()
        np.fill_diagonal(allowed, False)
        self.uniform = np.flatnonzero(allowed)
        self.by_head = self.complements(allowed)
        self.by_tail = self.complements(allowed.T)
        similarity = np.where(target > 0, target, morgan)
        prox = np.zeros_like(similarity)
        for partner in range(self.n):
            heads = adjacency[:, partner]
            tails = adjacency[partner]
            if heads.any():
                np.maximum(prox[:, partner], similarity[:, heads].max(axis=1), out=prox[:, partner])
            if tails.any():
                np.maximum(prox[partner], similarity[:, tails].max(axis=1), out=prox[partner])
        values = prox.ravel()[self.uniform]
        ties = np.random.default_rng([*INNER_SEED, 23]).permutation(len(values))
        ranked = np.lexsort((ties, values))
        p50, p75, p85 = (int(q * len(values)) for q in (.50, .75, .85))
        self.reliable = self.uniform[ranked[:p75]]
        self.semi_hard = self.uniform[ranked[p50:p85]]
        self.audit = dict(uniform=len(self.uniform), reliable=len(self.reliable), semi_hard=len(self.semi_hard),
                          proximity=dict(cutpoints={str(q): float(values[ranked[i]]) for q, i in
                                                    ((50, p50), (75, p75), (85, p85))},
                                         tie_rng=[*INNER_SEED, 23], reliable_sha256=hash_array(self.reliable),
                                         semi_hard_sha256=hash_array(self.semi_hard)))

    @staticmethod
    def complements(mask):
        _, candidates = np.nonzero(mask)
        counts = mask.sum(axis=1)
        return candidates, np.r_[0, counts.cumsum()], counts

    def corrupt(self, positive, rng):
        h, t = np.divmod(positive, self.n)
        replace_head = rng.random(len(positive)) < .5
        from_head, head_start, head_count = self.by_head
        from_tail, tail_start, tail_count = self.by_tail
        replace_head = (replace_head | (head_count[h] == 0)) & (tail_count[t] > 0)
        if (np.where(replace_head, tail_count[t], head_count[h]) == 0).any():
            raise ValueError('A training positive has no valid corruption')
        h, t = h.copy(), t.copy()
        selected = t[replace_head]
        h[replace_head] = from_tail[tail_start[selected] + rng.integers(tail_count[selected])]
        selected = h[~replace_head]
        t[~replace_head] = from_head[head_start[selected] + rng.integers(head_count[selected])]
        return h * self.n + t

    def sample(self, strategy, positive, rng):
        repeated = np.repeat(positive, NEG_RATIO)
        n = len(repeated)
        if strategy in ('uniform_bce', 'nnpu_uniform'):
            negative = rng.choice(self.uniform, n, replace=False)
        elif strategy == 'corrupt_deg_bce':
            negative = self.corrupt(repeated, rng)
        elif strategy == 'reliable_neg_bce':
            negative = rng.choice(self.reliable, n, replace=False)
        elif strategy == 'mixed_hard_bce':
            slots = rng.permutation(n)
            first, second = n//2, n//2 + n//4
            negative = np.empty(n, dtype=np.int64)
            negative[slots[:first]] = rng.choice(self.uniform, first, replace=False)
            negative[slots[first:second]] = self.corrupt(repeated[slots[first:second]], rng)
            negative[slots[second:]] = rng.choice(self.semi_hard, n-second, replace=False)
        else:
            raise ValueError(f'Unknown strategy {strategy}')
        h, t = np.divmod(negative, self.n)
        if (h == t).any() or self.adjacency[h, t].any():
            raise ValueError(f'{strategy} sampled a self-loop or an inner-training positive')
        if strategy == 'corrupt_deg_bce':
            source_h, source_t = np.divmod(repeated, self.n)
            if not ((h == source_h) ^ (t == source_t)).all():
                raise ValueError('Corruption must preserve exactly one endpoint')
        return negative.reshape(-1, NEG_RATIO)


def nonparametric(split, train_sim, cold_sim):
    """Propagate directed binary adjacency over a similarity neighborhood."""
    adjacency = split.adjacency.astype(float)
    morgan, target = cold_sim
    n = len(split.known)
    degree = np.stack((adjacency.sum(0), adjacency.sum(1))) / n
    scores = {'partner_degree_prior': np.broadcast_to(degree, split.labels.shape)}

    def vote(weights):
        return np.stack((weights @ adjacency, weights @ adjacency.T), axis=1)

    for k in KS:
        chem, mech = (top_weights(scores, k) for scores in cold_sim)
        scores[f'morgan_knn_existence_k{k}'] = vote(chem)
        scores[f'target_knn_existence_k{k}'] = vote(mech)
        scores[f'knn_existence_k{k}'] = vote(np.where(mech.any(1)[:, None], mech, chem))
    diffusions = []
    for sim, cold in zip(train_sim, (morgan, target)):
        graph = sim.copy()
        np.fill_diagonal(graph, 0.)
        incoming = csr_matrix(top_weights(graph, GRAPH_K).T)
        walk = top_weights(cold, GRAPH_K)
        accumulated = walk.copy()
        arms = {}
        for step in range(1, max(HOPS)+1):
            walk = (incoming @ walk.T).T
            accumulated += WALK_DECAY**step * walk
            if step in HOPS:
                arms[step] = normalize(accumulated)
        diffusions.append(arms)
    for hop in HOPS:
        chem, mech = (arm[hop] for arm in diffusions)
        scores[f'diffusion_existence_h{hop}'] = vote(np.where(mech.any(1)[:, None], mech, chem))
    return scores


def validation_pairs(split, index):
    n, c = len(split.known), len(split.cold)
    cold = np.repeat(index[n:], 2*n)
    partner = np.tile(np.tile(index[:n], 2), c)
    cold_head = np.tile(np.repeat((True, False), n), c)
    heads, tails = np.where(cold_head, cold, partner), np.where(cold_head, partner, cold)
    if len(heads) != split.labels.size or np.unique(heads * len(index) + tails).size != len(heads):
        raise ValueError('Validation candidates do not exhaust the directed single-cold pool')
    return heads, tails


def existence_batcher(split):
    """Reconcile the cached graph width with the requested 55-channel existence model."""
    ids = np.r_[split.known, split.cold]
    graphs, substructures = load_graphs(GRAPH_CACHE, set(ids))
    training_features = torch.cat([graphs[drug].x for drug in split.known]).numpy()
    width = training_features.shape[1]
    required = MODEL_ARGS['in_features']
    if width < required:
        raise ValueError(f'Graph cache has {width} channels, expected at least {required}')
    variances = np.var(training_features, axis=0, dtype=np.float64)
    columns = np.sort(np.argsort(-variances, kind='stable')[:required])
    for graph in graphs.values():
        graph.x = graph.x[:, columns].contiguous()
    batcher = CollateDrugPairs(graphs, substructures)
    indices = np.array([batcher.drug_indices[drug] for drug in ids])
    audit = dict(source_width=width, output_width=required, zero_based_columns=columns.tolist(),
                 method='Keep the 55 highest-variance cached channels using nodes of inner training drugs only. '
                        'Break ties by channel index and preserve original channel order.')
    return batcher, indices, audit


def batches(batcher, pairs, executor):
    """Prepare one integer-index batch ahead of GPU work."""
    iterator = iter(pairs)

    def prepare(pair):
        head, tail, extra = pair
        return batcher.indexed(head, tail), extra

    pending = executor.submit(prepare, next(iterator))
    for pair in iterator:
        current = pending.result()
        pending = executor.submit(prepare, pair)
        yield current
    yield pending.result()


def train_pairs(pool, strategy, epoch, index, max_steps=None):
    rng = np.random.default_rng([*INNER_SEED, epoch, 1])
    positive = rng.permutation(pool.positive)
    # One positive and two U rows per group. 510 fills the 512-row budget with whole groups.
    groups = BATCH_SIZE // (1 + NEG_RATIO)
    if max_steps is not None:
        positive = positive[:groups * max_steps]
    negative = pool.sample(strategy, positive, np.random.default_rng([*INNER_SEED, epoch, 2]))
    for start in range(0, len(positive), groups):
        stop = start + groups
        h, t = np.divmod(np.r_[positive[start:stop], negative[start:stop].ravel()], pool.n)
        yield index[h], index[t], len(positive[start:stop])


def nnpu_risk(p, u, prior):
    positive_risk = prior * torch.sigmoid(-p).mean()
    negative_risk = torch.sigmoid(u).mean() - prior * torch.sigmoid(p).mean()
    corrected = negative_risk < 0
    # Kiryo et al. beta=0 and gamma=1. Reverse only the negative-risk gradient below zero.
    objective = torch.where(corrected, -negative_risk, positive_risk + negative_risk)
    reported = positive_risk + negative_risk.clamp_min(0)
    return objective, reported, corrected


def forward(model, batch):
    return model.classify(*(graph.to('cuda', non_blocking=True) for graph in batch)).squeeze(-1)


def train_epoch(model, optimizer, batcher, pairs, executor, strategy, prior, *, smoke=False):
    model.train()
    torch.set_float32_matmul_precision('high')
    stats = torch.zeros(4, device='cuda')
    samples, steps = 0, 0
    for batch, n_pos in batches(batcher, pairs, executor):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = forward(model, batch).float()
        if logits.shape != ((1 + NEG_RATIO) * n_pos,):
            raise ValueError(f'Unexpected training logit shape {logits.shape}')
        p, u = logits[:n_pos], logits[n_pos:]
        if strategy == 'nnpu_uniform':
            loss, risk, corrected = nnpu_risk(p / NNPU_TEMPERATURE, u / NNPU_TEMPERATURE, prior)
        else:
            labels = torch.arange(logits.numel(), device=logits.device) < n_pos
            loss = F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))
            risk, corrected = loss, logits.new_zeros(())
        loss.backward()
        if smoke:
            grad = torch.linalg.vector_norm(model.KGE.rel_emb.weight.grad).item()
            if not math.isfinite(grad) or grad < 1e-8 or grad > 1e3:
                raise ValueError(f'{strategy} invalid existence-head gradient norm {grad}')
        optimizer.step()
        with torch.no_grad():
            n = logits.numel()
            stats += torch.stack((risk * n, p.sum(), u.sum(), corrected.to(logits.dtype)))
        samples += n
        steps += 1
    risk, positive, unlabeled, corrections = stats.tolist()
    result = dict(loss=risk/samples, train_positive_mean_logit=positive*(1+NEG_RATIO)/samples,
                  train_unlabeled_mean_logit=unlabeled*(1+NEG_RATIO)/(NEG_RATIO*samples),
                  corrected_batches=int(corrections), batches=steps, samples=samples)
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError(f'{strategy} produced a non-finite training statistic')
    if smoke:
        result['existence_head_grad_norm'] = grad
    return result


@torch.inference_mode()
def predict(model, batcher, pairs, executor, limit=None):
    model.eval()
    torch.set_float32_matmul_precision('highest')
    heads, tails = pairs
    size = len(heads) if limit is None else min(limit, len(heads))
    chunks = ((heads[i:min(i+BATCH_SIZE, size)], tails[i:min(i+BATCH_SIZE, size)], i)
              for i in range(0, size, BATCH_SIZE))
    result = torch.empty(size, device='cuda')
    for batch, start in batches(batcher, chunks, executor):
        logits = forward(model, batch)
        expected = min(BATCH_SIZE, size-start)
        if logits.shape != (expected,):
            raise ValueError(f'Unexpected inference logit shape {logits.shape}')
        result[start:start+expected] = logits
    logits = result.cpu().numpy()
    if not np.isfinite(logits).all():
        raise ValueError('Validation produced non-finite logits')
    return logits


def per_drug(labels, scores, recall_ks=RECALL_KS):
    y = labels.reshape(len(labels), -1)
    s = scores.reshape(y.shape)
    result = np.full((len(y), 1+len(recall_ks)), np.nan)
    for i in np.flatnonzero(y.any(1)):
        truth, rank_score = y[i], s[i]
        result[i, 0] = average_precision_score(truth, rank_score)
        for j, k in enumerate(recall_ks, 1):
            k = min(k, len(truth))
            boundary = np.partition(rank_score, len(truth)-k)[-k]
            ahead, tied = rank_score > boundary, rank_score == boundary
            hit = truth[ahead].sum() + truth[tied].sum() * (k-ahead.sum()) / tied.sum()
            result[i, j] = hit / truth.sum()
    return result


def probability_metrics(y, probability):
    y, p = y.ravel(), probability.ravel()
    if not np.isfinite(p).all() or (p < -1e-12).any() or (p > 1+1e-12).any():
        raise ValueError('Invalid probability proxy')
    bins = np.minimum((np.clip(p, 0, 1) * 15).astype(int), 14)
    ece = np.abs(np.bincount(bins, weights=p-y, minlength=15)).sum() / len(p)
    return dict(brier=float(np.mean((p-y)**2)), ece=float(ece),
                positive_mean=float(p[y].mean()), unlabeled_mean=float(p[~y].mean()))


def metrics(y, score, probability, g3, tertiles, *, raw_probability=None):
    rows = per_drug(y, score)
    means = np.nanmean(rows, axis=0)
    names = ('macro_aupr', *(f'recall_at_{k}' for k in RECALL_KS))
    rank = dict(zip(names, means.tolist()))
    rank.update(global_aupr=float(average_precision_score(y.ravel(), score.ravel())),
                global_auroc=float(roc_auc_score(y.ravel(), score.ravel())))
    g3_rows = np.nanmean(rows[g3], axis=0)
    rank['G3'] = dict(global_aupr=float(average_precision_score(y[g3].ravel(), score[g3].ravel())),
                      macro_aupr=float(g3_rows[0]), recall_at_100=float(g3_rows[2]))
    rank['partner_degree_tertile_aupr'] = {
        group: float(average_precision_score(y[:, :, ids].ravel(), score[:, :, ids].ravel()))
        for group, ids in tertiles.items()
    }
    rank['calibration'] = probability_metrics(y, probability)
    if raw_probability is not None:
        rank['raw_calibration'] = probability_metrics(y, raw_probability)
    return rank, rows


def save_json(path, content):
    temp = path.with_suffix('.pending.json')
    write_json(temp, content)
    temp.replace(path)


def save_torch(path, content):
    temp = path.with_suffix('.pending.pt')
    torch.save(content, temp)
    temp.replace(path)


def optimizer_bundle():
    torch.manual_seed(SEED)
    model = HDN_DDI(**MODEL_ARGS).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=GAMMA)
    return model, optimizer, scheduler


def benchmark_strategy(name, output, protocol_hash, pool, index, batcher, val_pairs, split, prior, executor):
    case = output / name
    case.mkdir(exist_ok=True)
    last, best = case / 'last.pt', case / 'best.pt'
    model, optimizer, scheduler = optimizer_bundle()
    history = []
    best_epoch, best_macro = None, -math.inf
    best_this_run = None
    if last.exists():
        state = torch.load(last, weights_only=True, map_location='cpu')
        if state['protocol_sha256'] != protocol_hash or state['strategy'] != name:
            raise ValueError(f'{last} belongs to a different experiment protocol')
        history = state['history']
        best_epoch, best_macro = state['best_epoch'], state['best_macro_aupr']
        best_this_run = state['best']
        if len(history) < EPOCHS:
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
        print(f'{name}: resuming after epoch {len(history)}', flush=True)
        del state
    for epoch in range(len(history)+1, EPOCHS+1):
        start = perf_counter()
        # The initialization, dropout stream and positive order are shared across arms.
        torch.manual_seed(SEED + epoch)
        current_lr = optimizer.param_groups[0]['lr']
        record = train_epoch(model, optimizer, batcher, train_pairs(pool, name, epoch, index), executor, name, prior)
        record.update(epoch=epoch, lr=current_lr, train_seconds=perf_counter()-start)
        scheduler.step()
        print(f"{name} epoch {epoch:02d}/{EPOCHS} loss {record['loss']:.5f} "
              f"train {record['train_seconds']:.1f}s, nnPU corrections {record['corrected_batches']}", flush=True)
        if epoch in EVAL_EPOCHS:
            start = perf_counter()
            scores = predict(model, batcher, val_pairs, executor).reshape(split.labels.shape)
            macro = float(np.nanmean(per_drug(split.labels, scores, ())[:, 0]))
            global_ap = float(average_precision_score(split.labels.ravel(), scores.ravel()))
            record.update(val_global_aupr=global_ap, val_macro_aupr=macro, validation_seconds=perf_counter()-start,
                          validation_logit_std=float(scores.std()),
                          validation_unique_logits=int(np.unique(scores).size))
            print(f"{name} epoch {epoch:02d} full val AP {global_ap:.5f} macro AP {macro:.5f} "
                  f"validation {record['validation_seconds']:.1f}s", flush=True)
            if macro > best_macro:
                best_epoch, best_macro = epoch, macro
                best_this_run = dict(protocol_sha256=protocol_hash, strategy=name, epoch=epoch,
                                     model={key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                                     logits=torch.from_numpy(scores.copy()))
        history.append(record)
        # Write the resumable model and its best epoch in one atomic transaction.
        latest = dict(protocol_sha256=protocol_hash, strategy=name, history=history,
                      best_epoch=best_epoch, best_macro_aupr=best_macro, best=best_this_run,
                      model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
        save_torch(last, latest)
    if best_this_run is None or best_this_run['epoch'] != best_epoch:
        raise ValueError(f'{name} selected epoch differs from its checkpoint')
    if not best.exists():
        save_torch(best, {**best_this_run, 'history': history})
    return best_this_run['logits'].numpy(), history, best_epoch, fingerprint(best)


def evaluate_models(split, cold_sim, nonparam_scores, neural, histories):
    y = split.labels
    density = split.adjacency.sum() / (len(split.known)*(len(split.known)-1))
    prior = 1.5 * density
    g3 = cold_sim[0].max(axis=1) < .40
    degree = split.adjacency.sum(0) + split.adjacency.sum(1)
    sorted_partners = np.argsort(degree, kind='stable')
    tertiles = dict(zip(('low', 'mid', 'high'), np.array_split(sorted_partners, 3)))
    report, drug_metrics, proxies = {}, {}, {}
    for name, score in nonparam_scores.items():
        report[name], drug_metrics[name] = metrics(y, score, score, g3, tertiles)
    best_knn = max((f'knn_existence_k{k}' for k in KS), key=lambda name: report[name]['macro_aupr'])
    best_diff = max((f'diffusion_existence_h{hop}' for hop in HOPS), key=lambda name: report[name]['macro_aupr'])
    hybrid_names = {}
    for name, score in neural.items():
        reference_prior = prior if name == 'nnpu_uniform' else 1/(1+NEG_RATIO)
        shift = float(logit(density) - logit(reference_prior))
        margin = score.astype(float) / (NNPU_TEMPERATURE if name == 'nnpu_uniform' else 1.)
        proxy = expit(margin + shift)
        proxies[name] = proxy
        report[name], drug_metrics[name] = metrics(y, score, proxy, g3, tertiles,
                                                   raw_probability=expit(margin))
        report[name].update(histories[name], prior_shift=shift, probability_reference_prior=reference_prior,
                            selected_logit_std=float(score.std()), selected_unique_logits=int(np.unique(score).size))
        if not report[name]['selected_logit_std'] > 1e-5:
            raise ValueError(f'{name} collapsed to a constant score')
        mix_names = []
        for w in BLEND_GRID:
            blend = w * nonparam_scores[best_knn] + (1-w) * proxy
            key = f'hybrid_p10_existence_{name}_w{w:.2f}'
            report[key], drug_metrics[key] = metrics(y, blend, blend, g3, tertiles)
            report[key].update(knn_weight=w, knn=best_knn, neural=name)
            mix_names.append(key)
        hybrid_names[name] = dict(best=max(mix_names, key=lambda key: report[key]['macro_aupr']),
                                  fixed_half=f'hybrid_p10_existence_{name}_w0.50', sweep=mix_names)
    strongest = max(STRATEGIES, key=lambda key: report[key]['macro_aupr'])
    hybrid_best = max((entry['best'] for entry in hybrid_names.values()), key=lambda key: report[key]['macro_aupr'])
    metadata = dict(best_neural=strongest, best_knn=best_knn, best_diffusion=best_diff, best_hybrid=hybrid_best,
                    hybrids=hybrid_names, g3_candidates=int(y[g3].size), g3_positives=int(y[g3].sum()),
                    g3_drugs=int(g3.sum()), g3_drugs_with_positives=int(y[g3].any(axis=(1, 2)).sum()),
                    partner_tertiles={key: dict(partners=split.known[ids].tolist(),
                                               min_degree=int(degree[ids].min()), max_degree=int(degree[ids].max()),
                                               candidates=int(y[:, :, ids].size), positives=int(y[:, :, ids].sum()))
                                      for key, ids in tertiles.items()})
    return report, drug_metrics, proxies, metadata


def bootstrap(labels, rows, metadata):
    eligible = labels.any(axis=(1, 2))
    n = int(eligible.sum())
    rng = np.random.default_rng([4078, SEED])
    draws = rng.exponential(size=(BOOTSTRAP, n))
    draws /= draws.sum(1, keepdims=True)
    strongest, knn, diff = (metadata[key] for key in ('best_neural', 'best_knn', 'best_diffusion'))
    combos = [(strongest, arm) for arm in ('uniform_bce', 'corrupt_deg_bce', knn, diff)]
    hybrids = dict.fromkeys([metadata['best_hybrid'], *(v['best'] for v in metadata['hybrids'].values()),
                             *(v['fixed_half'] for v in metadata['hybrids'].values())])
    combos.extend((arm, base) for arm in hybrids for base in (knn, diff))
    results = {}
    for left, right in dict.fromkeys(combos):
        delta = 100 * (rows[left][eligible][:, [0, 2]] - rows[right][eligible][:, [0, 2]])
        boot = draws @ delta
        results[f'{left}_minus_{right}'] = {name: interval(delta[:, i].mean(), boot[:, i])
                                             for i, name in enumerate(('macro_aupr', 'recall_at_100'))}
    return dict(seed=[4078, SEED], draws=BOOTSTRAP, unit='cold drug with a positive', differences_pp=results)


def smoke_check(split, pool, index, batcher, pairs, prior, executor):
    h, t = [p[:4] for p in pairs]
    id_order = sorted(batcher.drug_indices, key=batcher.drug_indices.get)
    old = batcher([(id_order[i], id_order[j], 0) for i, j in zip(h, t)])
    for original, current in zip(old, batcher.indexed(h, t)):
        for key in current.keys():
            if torch.is_tensor(current[key]):
                torch.testing.assert_close(current[key], original[key], rtol=0, atol=0)
            elif current[key] != original[key]:
                raise ValueError(f'Indexed batch mismatch in {key}')
    # Exercise both the positive-risk and gradient-ascent branches.
    for margins, correction in (((.4, -.4), False), ((4., -4.), True)):
        p, u = (torch.tensor([margin], device='cuda', requires_grad=True) for margin in margins)
        objective, risk, corrected = nnpu_risk(p, u, prior)
        objective.backward()
        if corrected.item() != correction or risk.item() < 0 or not u.grad.abs().item() > 1e-8:
            raise ValueError('nnPU correction or gradient failed the smoke check')
        assert (u.grad.item() < 0) == correction
    for name in STRATEGIES:
        model, optimizer, _ = optimizer_bundle()
        start = perf_counter()
        record = train_epoch(model, optimizer, batcher, train_pairs(pool, name, 1, index, max_steps=10),
                             executor, name, prior, smoke=True)
        train_time = perf_counter()-start
        start = perf_counter()
        p = predict(model, batcher, pairs, executor, limit=8192)
        score_time = perf_counter()-start
        margin = p.astype(float) / (NNPU_TEMPERATURE if name == 'nnpu_uniform' else 1.)
        if p.std() <= 1e-5 or not np.std(expit(margin)) > 1e-6:
            raise ValueError(f'{name} failed the non-collapse smoke test: '
                             f'logit range [{p.min()}, {p.max()}], probability SD {expit(margin).std()}, {record}')
        print(f"{name} smoke passed. Loss {record['loss']:.6f}, head gradient "
              f"{record['existence_head_grad_norm']:.6f}, logit SD {p.std():.5f}, "
              f"train {train_time:.1f}s/{record['batches']} steps, FP32 scoring {score_time:.1f}s/{len(p)} pairs",
              flush=True)
    print(f'Smoke passed on {split.labels.size:,} aligned validation candidates', flush=True)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('This benchmark requires a CUDA device')
    print('Verifying the frozen seed-42 split', flush=True)
    split = inner_split()
    train_sim, cold_sim, targets = similarities(split)
    pool = NegativePools(split.adjacency, *train_sim)
    density = len(pool.positive)/(pool.n*(pool.n-1))
    prior = 1.5*density
    batcher, index, graph_features = existence_batcher(split)
    val_pairs = validation_pairs(split, index)
    print(f'{len(split.known)} known drugs, {len(split.cold)} inner cold drugs, '
          f'{len(pool.positive):,} training positives, {split.labels.size:,} validation candidates '
          f'({split.labels.sum():,} positives), train density {density:.8f}, nnPU prior {prior:.8f}', flush=True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        if args.smoke:
            smoke_check(split, pool, index, batcher, val_pairs, prior, executor)
            return
        out = args.out
        out.mkdir(parents=True, exist_ok=True)
        protocol_path = out / 'protocol.json'
        protocol = dict(split=split.audit, target_source=targets, graph=fingerprint(GRAPH_CACHE),
                        code=[fingerprint(HERE / path) for path in
                              (Path(__file__).name, 'pair_batch.py', 'models.py', 'layers.py', 'nonparametric_ddi86.py')],
                        model=MODEL_ARGS, graph_features=graph_features, device=torch.cuda.get_device_name(),
                        torch_version=str(torch.__version__),
                        strategy_names=STRATEGIES, negative_pools=pool.audit, training_density=density, nnpu_prior=prior,
                        nnpu_beta=0., nnpu_gamma=1., nnpu_loss='bounded sigmoid',
                        nnpu_logit_temperature=NNPU_TEMPERATURE, optimizer='fused Adam',
                        training_autocast='bfloat16',
                        train_float32_matmul_precision='high', eval_float32_matmul_precision='highest',
                        learning_rate=LR, weight_decay=WEIGHT_DECAY, scheduler='ExponentialLR', gamma=GAMMA,
                        batch_size_cap=BATCH_SIZE, effective_full_training_batch=(BATCH_SIZE//(1+NEG_RATIO))*(1+NEG_RATIO),
                        neg_ratio=NEG_RATIO, epochs=EPOCHS, eval_epochs=EVAL_EPOCHS, initialization_seed=SEED,
                        hybrid_weights=BLEND_GRID, knn_k=KS, diffusion_hops=HOPS, bootstrap_draws=BOOTSTRAP)
        if protocol_path.exists():
            if read_json(protocol_path) != json.loads(json.dumps(protocol)):
                raise ValueError(f'Existing protocol differs at {protocol_path}')
        else:
            save_json(protocol_path, protocol)
        protocol_hash = fingerprint(protocol_path)['sha256']
        neural, histories = {}, {}
        start = perf_counter()
        for name in STRATEGIES:
            scores, history, epoch, checkpoint = benchmark_strategy(
                name, out, protocol_hash, pool, index, batcher, val_pairs, split, prior, executor)
            neural[name] = scores
            histories[name] = dict(best_epoch=epoch, history=history, checkpoint=checkpoint)
        print('Scoring nonparametric baselines, hybrids and paired intervals', flush=True)
        base_scores = nonparametric(split, train_sim, cold_sim)
        report, rows, proxies, selection = evaluate_models(split, cold_sim, base_scores, neural, histories)
        paired = bootstrap(split.labels, rows, selection)
        winner = selection['best_neural']
        blend = selection['best_hybrid']
        knn, diffusion = selection['best_knn'], selection['best_diffusion']
        recipe = report[blend]
        hybrid = recipe['knn_weight'] * base_scores[knn] + (1-recipe['knn_weight']) * proxies[recipe['neural']]
        tmp, path = out / 'winning-inner-val-scores.pending.npz', out / 'winning-inner-val-scores.npz'
        np.savez_compressed(tmp, cold_drugs=split.cold, known_drugs=split.known, y_exist=split.labels,
                            cold_head_axis=np.asarray([True, False]), winner=winner, logits=neural[winner],
                            prior_shifted_probability=proxies[winner], best_knn=base_scores[knn],
                            best_diffusion=base_scores[diffusion], best_hybrid=hybrid,
                            metric_arms=np.asarray(list(rows)), per_drug_metrics=np.stack(list(rows.values())))
        tmp.replace(path)
        notes = (
            'A background pair has no annotation in the applicable outer-training subset. It may be a real interaction.',
            'Per-drug metrics omit cold drugs with zero recorded positives. Recall uses fractional inclusion of score ties '
            'at K across both directions. Degree tertiles rank partners by total degree, breaking ties by drug ID.',
            'Analytical shifts use inner-training annotation density. For BCE arms the reference is one positive per '
            'three samples, and the shift only corrects an intercept. Degree or similarity selection can change the score '
            'distribution. For nnPU, shifting the sigmoid proxy from the training PU prior is descriptive because '
            'the bounded surrogate does not estimate calibrated posterior probabilities.',
            'The best epoch, k, diffusion depth and hybrid weight are chosen on this inner validation pool. '
            'The paired intervals summarize validation performance conditional on those choices.',
        )
        summary = dict(protocol=fingerprint(protocol_path), split=split.audit, training_density=density, nnpu_prior=prior,
                       selection=selection, metrics=report, paired_bootstrap=paired, notes=notes,
                       winning_scores=fingerprint(path), seconds_since_training_loop_start=perf_counter()-start)
        save_json(out / 'summary.json', summary)
        print(f"Best neural {winner}, best hybrid {blend}. Saved {out / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Check leakage, batching and gradients with short GPU runs')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out = args.out.resolve()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args)


if __name__ == '__main__':
    main()

"""Frozen three-seed HDN-DDI existence probes for Iteration V2."""
import argparse
import ast
import hashlib
import json
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from evaluate_long_tail_three_seeds_stage2 import frozen_split
from pair_batch import segments
from train_ddi86 import GRAPH_CACHE, SA_DDI, CollateDrugPairs, HDN_DDI, audit_split, load_graphs, make_loader
from train_inner_coldval_backbones import make_inner_split

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'save/ddi86/frozen-three-seeds'
OUTPUT = ROOT / 'save/ddi86/iteration_v2/probes'
SEEDS = (42, 1002, 1005)
CLASSES = np.arange(86)
LAMBDAS = (0., .1, .25, .5, .75, 1., 2.)
GAMMAS = (0., .1, .25, .5, .75, 1.)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write('\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def note(message):
    print(message, flush=True)


def distribution_metrics(y, predicted):
    support = np.bincount(y, minlength=86)
    calls = np.bincount(predicted, minlength=86)
    hits = np.bincount(y[y == predicted], minlength=86)
    recall = hits / np.maximum(support, 1)
    f1 = 2 * hits / np.maximum(support + calls, 1)
    return support, f1, recall


def load_seed(rows, split_fn, seed):
    split_path = frozen_split(seed)
    config = read(split_path.parents[1] / 'config.json')
    parts, audit = split_fn(rows, seed)
    audit = audit_split(parts, audit)
    if audit != read(split_path) or sha(SA_DDI / 'dataset.py') != config['split_source_sha256']:
        raise ValueError(f'Archived split mismatch for {seed}')
    if Path(config['graphs']).resolve() != GRAPH_CACHE.resolve():
        raise ValueError('Unexpected graph cache in archive')
    checkpoint = split_path.with_name('best.pt')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['class_ids'] != list(range(1, 87)) or saved['epoch'] != read(
            split_path.with_name('metrics.json'))['best_epoch']:
        raise ValueError(f'Checkpoint class mapping or epoch mismatch for {seed}')
    model = HDN_DDI(**saved['model_args']).cuda().eval().requires_grad_(False)
    model.load_state_dict(saved['state_dict'], strict=True)
    provenance = dict(seed=seed, checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                      epoch=saved['epoch'], split_sha256=sha(split_path), rows=audit['split_sizes'],
                      row_sha256=audit['row_index_sha256'], batch=config['evaluation_batch_size'],
                      model_args=saved['model_args'], reuse_self_loops=model.reuse_self_loops,
                      inter_self_loops=[block.interAtt.inter.add_self_loops for block in model.blocks])
    return parts, model, provenance


@torch.inference_mode()
def infer(model, collate, rows, batch, reverse=False):
    if reverse:
        rows = rows.rename(columns={'ID1': 'ID2', 'ID2': 'ID1'})
    logits, labels = [], []
    for head, tail, cross, target in make_loader(rows, collate, batch):
        logits.append(model.classify(head.cuda(), tail.cuda(), cross.cuda()).cpu().numpy())
        labels.append(target.numpy())
    np.testing.assert_array_equal(np.concatenate(labels), rows.Y)
    return np.concatenate(logits)


def baseline(model, collate, test, meta, compute):
    logits = infer(model, collate, test, meta['batch'])
    probability = torch.from_numpy(logits).cuda().softmax(1).cpu().numpy()
    actual = compute(probability, test.Y.to_numpy())
    seed = meta['seed']
    expected = read(ARCHIVE / 'summary.json')['seeds'][str(seed)]['metrics']['HDN']
    for name in ('F1', 'AUPR'):
        np.testing.assert_allclose(actual[name], expected[name], atol=1e-4, rtol=0,
                                   err_msg=f'seed {seed} {name}')
    path = Path(meta['checkpoint']).with_name('test-scores.npz')
    with np.load(path) as saved:
        for key, expected_rows in [('row', test.index), ('y', test.Y)]:
            np.testing.assert_array_equal(saved[key], expected_rows)
        np.testing.assert_array_equal(probability.argmax(1), saved['p'].argmax(1))
        max_error = float(np.max(np.abs(probability - saved['p'])))
    note(f"Baseline {seed}: {actual['F1']:.8f} / {actual['AUPR']:.8f} (max probability delta {max_error:.3g})")
    return logits, dict(**meta, metrics=actual, archived_metrics=expected, max_probability_error=max_error)


def data():
    sys.path.insert(0, str(SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    from metrics import compute_type_metrics

    rows, _, _ = load_drug_type_data(SA_DDI / 'data/drugbank.tab',
                                    SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    collate = CollateDrugPairs(*load_graphs(GRAPH_CACHE, drug_ids(rows)))
    return rows, collate, split_single_cold_drug_types, compute_type_metrics


def baseline_gate(rows, collate, split_fn, compute):
    baselines, logits_by_seed = [], {}
    for seed in SEEDS:
        parts, model, meta = load_seed(rows, split_fn, seed)
        logits, result = baseline(model, collate, parts[2], meta, compute)
        baselines.append(result)
        logits_by_seed[seed] = logits
    mean = {key: float(np.mean([x['metrics'][key] for x in baselines])) for key in ('F1', 'AUPR')}
    np.testing.assert_allclose(list(mean.values()), [.6271, .6788], atol=1e-4, rtol=0)
    return dict(mean=mean, seeds=baselines), logits_by_seed


def class_groups(train):
    counts = np.bincount(train.Y, minlength=86)
    low, high = np.quantile(counts, [.25, .75])
    return {'Head': counts >= high, 'Middle': (counts > low) & (counts < high), 'Tail': counts <= low}


def row_groups(frame):
    return {'All': np.ones(len(frame), dtype=bool),
            **{key: frame.group.eq(key).to_numpy() for key in ('G1', 'G2', 'G3')},
            **{f'{role.capitalize()}-cold': frame.cold_role.eq(role).to_numpy() for role in ('head', 'tail')}}


def macro_f1(logits, y):
    support, f1, _ = distribution_metrics(y, logits.argmax(1))
    return float(f1[support > 0].mean())


class Comparisons:
    def __init__(self, seed, train, test, frame, baseline_logits):
        self.seed = seed
        self.y = test.Y.to_numpy()
        self.slices = row_groups(frame)
        self.classes = class_groups(train)
        self.rows = []
        self.reference = self.evaluate(baseline_logits)
        self.add('HDN', 'baseline', baseline_logits)

    def evaluate(self, logits):
        probabilities = softmax(logits, axis=1)
        predicted = probabilities.argmax(1)
        results = {}
        for group, mask in self.slices.items():
            y = self.y[mask]
            support, f1, recall = distribution_metrics(y, predicted[mask])
            # Use all rows for event-frequency slices so false positives stay in the denominator.
            present = support > 0
            cls = CLASSES[present]
            ap = np.zeros(86)
            if len(cls):
                ap[cls] = average_precision_score(y[:, None] == cls, probabilities[mask][:, cls], average=None)
            selections = {group: present}
            if group == 'All':
                selections.update({key: value & present for key, value in self.classes.items()})
            for name, selected in selections.items():
                if not selected.any():
                    continue
                results[name] = dict(rows=int(support[selected].sum()), classes=int(selected.sum()),
                                     f1=float(f1[selected].mean()), ap=float(ap[selected].mean()),
                                     recall=float(recall[selected].mean()))
        return results

    def add(self, probe, arm, logits, **extra):
        results = self.reference if probe == 'HDN' else self.evaluate(logits)
        for group, metrics in results.items():
            delta = {f'delta_{key}': metrics[key] - self.reference[group][key] for key in ('f1', 'ap', 'recall')}
            self.rows.append(dict(seed=self.seed, probe=probe, arm=arm, group=group, **metrics, **delta, **extra))
        return results


@contextmanager
def zero_interaction(model):
    with ExitStack() as stack:
        for block in model.blocks:
            handle = block.interAtt.register_forward_hook(
                lambda module, args, output: tuple(torch.zeros_like(value) for value in output))
            stack.callback(handle.remove)
        yield


def shuffled_edges(src, dst, permutation):
    src_nodes = src.y.eq(1).nonzero().flatten().numpy()
    dst_nodes = dst.y.eq(1).nonzero().flatten().numpy()
    src_count = np.bincount(src.batch[src_nodes].numpy(), minlength=len(permutation))
    dst_count = np.bincount(dst.batch[dst_nodes].numpy(), minlength=len(permutation))
    src_start = np.cumsum(src_count) - src_count
    dst_start = np.cumsum(dst_count) - dst_count
    partner_count = src_count[permutation]
    owner, offset = segments(partner_count * dst_count)
    edges = np.stack((src_nodes[src_start[permutation[owner]] + offset % partner_count[owner]],
                      dst_nodes[dst_start[owner] + offset // partner_count[owner]]))
    return torch.from_numpy(edges).cuda()


@torch.inference_mode()
def shuffled_interaction(model, collate, test, batch, seed):
    rng = np.random.default_rng([seed, 101])
    logits, same_drug, directions = [], 0, 0
    for start, (head, tail, cross, labels) in enumerate(make_loader(test, collate, batch)):
        n = len(labels)
        order = rng.permutation(n)
        permutation = np.empty(n, dtype=int)
        permutation[order] = np.roll(order, 1)
        part = test.iloc[start * batch:start * batch + n]
        for column in ('ID1', 'ID2'):
            ids = part[column].to_numpy()
            same_drug += int(np.sum(ids == ids[permutation]))
        directions += 2 * n
        to_tail = shuffled_edges(head, tail, permutation)
        to_head = shuffled_edges(tail, head, permutation)

        def replace(module, args, output=None):
            h, t, _ = args
            xh, xt = F.elu(h.x), F.elu(t.x)
            return module.inter((xt, xh), to_head), module.inter((xh, xt), to_tail)

        with ExitStack() as stack:
            for block in model.blocks:
                # Replace forward directly to avoid evaluating intact attention as well.
                module = block.interAtt
                original = module.forward
                module.forward = lambda *args, module=module: replace(module, args)
                stack.callback(setattr, module, 'forward', original)
            logits.append(model.classify(head.cuda(), tail.cuda(), cross.cuda()).cpu().numpy())
    return np.concatenate(logits), same_drug / directions


def effective_rank(singular, axis=-1):
    p = singular / np.maximum(singular.sum(axis=axis, keepdims=True), 1e-30)
    rank = np.exp(-(p * np.log(np.maximum(p, 1e-30))).sum(axis=axis))
    return np.where(singular.sum(axis=axis) > 0, rank, 0.)


def geometry_stats(nodes, edges, rng):
    x = np.concatenate(nodes).astype(np.float64)
    centered = x - x.mean(0)
    a, b = rng.integers(len(x), size=(2, 80000))
    keep = a != b
    a, b = a[keep], b[keep]

    def cosine(values, left, right):
        unit = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-20)
        return np.einsum('ij,ij->i', unit[left], unit[right])

    raw = cosine(x, a, b)
    residual = cosine(centered, a, b)
    rank = np.linalg.svd(centered, compute_uv=False)
    energy = np.concatenate(edges)
    return dict(nodes=len(x), pairs=len(a), raw_cosine=float(np.median(raw)),
                centered_cosine=float(np.median(residual)), mad=float((1 - raw).mean()),
                centered_mad=float((1 - residual).mean()), effective_rank=float(effective_rank(rank)),
                dirichlet_energy_per_cross_edge=float(energy.mean()))


@torch.inference_mode()
def geometry(model, collate, test, batch, seed):
    sample = test.sample(n=min(2000, len(test)), random_state=seed).sort_index()
    nodes, energies = [[[] for _ in range(7)] for _ in range(2)]
    entropy = [dict(sum=0., norm_sum=0., count=0, nondeterministic=0) for _ in model.blocks]
    cross_edge = None
    active_call = [0]

    def capture(position, h, t):
        nodes[position].extend([g.x[g.y == 1].cpu().numpy() for g in (h, t)])
        u, v = cross_edge
        energy = (h.x[u] - t.x[v]).square().sum(1)
        energies[position].append(energy.cpu().numpy())

    def attention_hook(position, module, args, output):
        # An eval-mode GAT supplies normalized weights per recipient and attention head.
        (sources, targets), weights = output[1]
        size = args[0][1].shape[0]
        counts = torch.bincount(targets, minlength=size)
        totals = torch.zeros((size, weights.shape[1]), device=weights.device)
        terms = -(weights * weights.clamp_min(1e-30).log())
        totals.index_add_(0, targets, terms)
        has_edges = counts > 0
        multiple = counts > 1
        record = entropy[position]
        record['sum'] += totals[has_edges].sum().item()
        record['norm_sum'] += (totals[multiple] / counts[multiple, None].float().log()).sum().item()
        record['count'] += int(has_edges.sum().item()) * weights.shape[1]
        record['nondeterministic'] += int(multiple.sum().item()) * weights.shape[1]
        active_call[0] += 1

    with ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            gat = block.interAtt.inter
            original = gat.forward
            gat.forward = lambda *a, original=original: original(*a, return_attention_weights=True)
            # Restore the GAT tensor return contract through a forward hook.
            def hook(module, args, output, i=i):
                attention_hook(i, module, args, output)
                return output[0]
            stack.callback(setattr, gat, 'forward', original)
            stack.callback(gat.register_forward_hook(hook).remove)
        for h, t, cross, _ in make_loader(sample, collate, min(batch, 128)):
            h, t, cross = h.cuda(), t.cuda(), cross.cuda()
            cross_edge = cross.edge_index
            model._encode_input(h)
            model._encode_input(t)
            capture(0, h, t)
            for i, block in enumerate(model.blocks):
                block(h, t, cross)
                capture(i + 1, h, t)
    assert active_call[0] > 0
    rng = np.random.default_rng([seed, 102])
    records = []
    for i, (x, edge) in enumerate(zip(nodes, energies)):
        att = entropy[i - 1] if i else None
        records.append(dict(seed=seed, position='Initial' if i == 0 else f'Block {i-1}', sampled_rows=len(sample),
                            sample_row_sha256=hashlib.sha256(sample.index.to_numpy(dtype='<i8').tobytes()).hexdigest(),
                            **geometry_stats(x, edge, rng),
                            inter_entropy=att['sum'] / att['count'] if att and att['count'] else None,
                            inter_entropy_normalized=att['norm_sum'] / att['nondeterministic']
                            if att and att['nondeterministic'] else None,
                            attention_receiver_heads=att['count'] if att else None))
    return records


def relations(model, classes):
    w = model.KGE.rel_emb.weight.detach().cpu().numpy()
    x = w.astype(np.float64)
    normed = x / np.linalg.norm(x, axis=1, keepdims=True)
    singular = np.linalg.svd(x.reshape(86, 128, 128), compute_uv=False)
    rank = effective_rank(singular)
    mean = x.mean(0)
    u, s, v = np.linalg.svd(x - mean, full_matrices=False)
    variance = np.cumsum(s ** 2) / (s ** 2).sum()
    ks = (4, 8, 16, 24, 32, 48)
    pca = {f'pca_{k}': (u[:, :k] * s[:k]) @ v[:k] + mean for k in ks if k != 4}
    interp = {}
    for weight in (0., .1, .25, .5, .75):
        candidate = normed.copy()
        candidate[classes['Tail']] = (1 - weight) * normed[classes['Tail']] + weight * normed.mean(0)
        interp[f'tail_mix_{weight:g}'] = candidate
    def unit(weights):
        return F.normalize(torch.as_tensor(weights, dtype=torch.float32, device='cuda'), dim=1)
    stats = dict(params=int(w.size), fraction=float(w.size / sum(p.numel() for p in model.parameters())),
                 ranks=rank.tolist(), mean_ranks={key: float(rank[mask].mean()) for key, mask in classes.items()},
                 explained_variance={k: float(variance[k - 1]) for k in ks})
    return stats, {key: unit(value) for key, value in pca.items()}, {key: unit(value) for key, value in interp.items()}


@torch.inference_mode()
def rescore(model, collate, rows, batch, matrices, *, capture=False, collect_readout=False):
    names = tuple(matrices)
    weights = torch.cat(list(matrices.values()))
    outputs, attentions, extra_scale, features = [], [], [], []
    for h, t, cross, _ in make_loader(rows, collate, batch):
        h, t, cross = h.cuda(), t.cuda(), cross.cuda()
        H, T, e = encode_readout(model, h, t, cross, features if collect_readout else None)
        H, T = F.normalize(H, dim=-1), F.normalize(T, dim=-1)
        pair = H.transpose(-2, -1) @ (e @ T)
        outputs.append(F.linear(pair.flatten(1), weights).cpu().numpy())
        if capture:
            attentions.append(e.cpu().numpy())
            # Unit-L1 attention preserves signs and relative weights while removing per-pair gain.
            extra_scale.append((pair.flatten(1) / e.abs().sum((1, 2)).clamp_min(1e-20)[:, None]
                                @ F.normalize(model.KGE.rel_emb.weight).T).cpu().numpy())
    scores = dict(zip(names, np.split(np.concatenate(outputs), len(names), axis=1)))
    return scores, np.concatenate(attentions) if attentions else None, (
        np.concatenate(extra_scale) if extra_scale else None), pack_features(features) if features else None


def describe(x):
    return dict(mean=float(x.mean()), sd=float(x.std()), min=float(x.min()), max=float(x.max()),
                median=float(np.median(x)), q05=float(np.quantile(x, .05)), q95=float(np.quantile(x, .95)))


def scale_stats(e, logits, scaled):
    l1 = np.abs(e).sum((1, 2))
    row_sd = logits.std(1)
    a = np.abs(e)
    return dict(e_scores=describe(e), absolute=describe(a), negative_fraction=float((e < 0).mean()),
                attention_l1=describe(l1), max_logits=describe(logits.max(1)), min_logits=describe(logits.min(1)),
                logits_sd=describe(row_sd), unit_l1_logits_sd=describe(scaled.std(1)),
                l1_logit_sd_pearson=float(np.corrcoef(l1, row_sd)[0, 1]))


def pool_fragments(graph):
    mask = graph.y == 1
    x, owner = graph.x[mask], graph.batch[mask]
    total = x.new_zeros(graph.graph_count, x.shape[1])
    total.index_add_(0, owner, x)
    count = torch.bincount(owner, minlength=graph.graph_count)
    maximum = torch.full_like(total, -torch.inf)
    maximum.scatter_reduce_(0, owner[:, None].expand_as(x), x, reduce='amax')
    return torch.cat((total / count[:, None], maximum), dim=1)


def encode_readout(model, h, t, cross, features=None):
    if features is None:
        return model.encode(h, t, cross)
    model._encode_input(h)
    model._encode_input(t)
    hs, ts, pooled = [], [], []
    for i, block in enumerate(model.blocks):
        _, _, rh, rt, *_ = block(h, t, cross)
        hs.append(rh)
        ts.append(rt)
        if i in (1, 5):
            pooled.append(torch.cat((pool_fragments(h), pool_fragments(t)), dim=1))
    H, T = torch.stack(hs, 1), torch.stack(ts, 1)
    virtual = torch.cat((H.flatten(1), T.flatten(1)), dim=1)
    features.append(tuple(x.cpu().numpy() for x in (virtual, *pooled)))
    return H, T, model.co_attention(H, T)


def pack_features(features):
    return tuple(np.concatenate(axis) for axis in zip(*features))


@torch.inference_mode()
def readout_features(model, collate, rows, batch):
    features = []
    for h, t, cross, _ in make_loader(rows, collate, batch):
        encode_readout(model, h.cuda(), t.cuda(), cross.cuda(), features)
    return pack_features(features)


class Readout(torch.nn.Module):
    def __init__(self, width, hidden, partial_input=0):
        super().__init__()
        self.linear = torch.nn.Linear(width, hidden)
        self.partial = torch.nn.Linear(partial_input, 1) if partial_input else None
        self.output = torch.nn.Linear(hidden + bool(partial_input), 86)
        if partial_input:
            self.register_buffer('indices', torch.linspace(0, width - 1, partial_input).long())

    def forward(self, x):
        z = self.linear(x)
        if self.partial is not None:
            z = torch.cat((z, self.partial(x.index_select(1, self.indices))), dim=1)
        return self.output(F.gelu(z))


def fit_readouts(model, collate, train, warm, test, test_features, batch, seed, comparison):
    start = perf_counter()
    train_features = readout_features(model, collate, train, batch)
    warm_features = readout_features(model, collate, warm, batch)
    note(f'B1-c {seed}: frozen train/warm features in {perf_counter()-start:.1f}s')
    labels = torch.tensor(train.Y.to_numpy(), device='cuda')
    warm_labels = warm.Y.to_numpy()
    input_width = train_features[0].shape[1]
    width_with_fragments = input_width + train_features[2].shape[1]
    # Each extra full hidden unit costs input_width weights, one bias and 86 output weights.
    wide, remainder = divmod(128 * (width_with_fragments + 87), input_width + 87)
    definitions = [('a_virtual', (0,), 128, 0), ('b_virtual_brics', (0, 2), 128, 0),
                   ('c_shallow_brics', (1,), 128, 0), ('d_final_brics', (2,), 128, 0),
                   ('e_virtual_matched', (0,), wide, remainder - 87)]
    metadata = {}
    for arm, inputs, hidden, partial in definitions:
        torch.manual_seed(seed)
        features = []
        for dataset in (train_features, warm_features, test_features):
            x = np.concatenate([dataset[i] for i in inputs], axis=1) if len(inputs) > 1 else dataset[inputs[0]]
            features.append(F.layer_norm(torch.from_numpy(x).cuda(), (x.shape[1],)))
        x, val, target = features
        head = Readout(x.shape[1], hidden, partial).cuda()
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0005)
        best = (-1., 0, None)
        for epoch in range(1, 16):
            for offsets in torch.randperm(len(train), device='cuda').split(1024):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(x[offsets]), labels[offsets])
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                logits = torch.cat([head(chunk) for chunk in val.split(4096)]).cpu().numpy()
            score = macro_f1(logits, warm_labels)
            if score > best[0]:
                best = (score, epoch, {key: value.detach().clone() for key, value in head.state_dict().items()})
        head.load_state_dict(best[2])
        with torch.no_grad():
            prediction = torch.cat([head(chunk) for chunk in target.split(4096)]).cpu().numpy()
        params = sum(p.numel() for p in head.parameters())
        comparison.add('B1-c', arm, prediction, selected_epoch=best[1], parameters=params)
        metadata[arm] = dict(parameters=params, epoch=best[1], warm_macro_f1=best[0])
        note(f'B1-c {seed}: {arm}, {params} parameters, warm-selected epoch {best[1]}')
        del features, x, val, target
    assert metadata['b_virtual_brics']['parameters'] == metadata['e_virtual_matched']['parameters']
    return dict(seconds=perf_counter()-start, models=metadata)


def profiles(rows):
    """Counts indexed by drug, with head, tail and role-agnostic channels."""
    drugs = sorted(drug_ids(rows))
    keys = {drug: i for i, drug in enumerate(drugs)}
    counts = np.zeros((len(drugs), 3, 86), dtype=np.int64)
    for role, column in enumerate(('ID1', 'ID2')):
        np.add.at(counts, (rows[column].map(keys), role, rows.Y), 1)
    counts[:, 2] = counts[:, 0] + counts[:, 1]
    return drugs, counts


def normalize_counts(counts, epsilon=.01):
    smoothed = counts + epsilon
    return smoothed / smoothed.sum(axis=-1, keepdims=True)


def cold_offsets(frame, drugs):
    index = {drug: i for i, drug in enumerate(drugs)}
    return frame.drug.map(index).to_numpy(), frame.cold_role.eq('tail').to_numpy(dtype=int)


def cold_counts(rows, frame):
    drugs = sorted(frame.drug.unique())
    offsets, roles = cold_offsets(frame, drugs)
    counts = np.zeros((len(drugs), 3, 86), dtype=np.int64)
    np.add.at(counts, (offsets, roles, rows.Y), 1)
    counts[:, 2] = counts[:, 0] + counts[:, 1]
    return drugs, counts


@torch.inference_mode()
def standalone_features(model, collate, drugs, batch):
    indices = np.array([collate.drug_indices[drug] for drug in drugs])
    result = []
    for chunk in np.array_split(indices, int(np.ceil(len(indices)/batch))):
        graph, _ = collate.molecule_batch(chunk)
        graph = graph.cuda()
        model._encode_input(graph)
        states = []
        for block in model.blocks:
            intra = block.intraAtt(graph)
            # Algebraically equivalent to pair encoding with all interAtt outputs zeroed.
            joined = torch.cat((intra, torch.zeros_like(intra)), dim=1)
            graph.x = block.pool(F.elu(block.norm(joined, graph.batch, batch_size=graph.graph_count)),
                                 graph.edge_index)
            states.append(graph.x[graph.molecular_nodes])
        result.append(torch.cat(states, dim=1).cpu().numpy())
    return np.concatenate(result)


def ridge_profiles(train_x, target, query_x, alphas):
    """Ridge on centered log profiles, with an unpenalized channel intercept."""
    from scipy.linalg import eigh

    parts = [np.zeros((len(query_x), 3, 86)) for _ in alphas]
    for role in range(3):
        mask = target[:, role].sum(1) > 0
        x, y = train_x[mask], np.log(normalize_counts(target[mask, role]))
        mean_x, mean_y = x.mean(0), y.mean(0)
        x = x - mean_x
        scale = np.sqrt((x ** 2).sum(axis=1).mean())
        x = x / max(scale, 1e-10)
        query = (query_x - mean_x) / max(scale, 1e-10)
        eigenvalues, vectors = eigh(x @ x.T)
        left = (query @ x.T) @ vectors
        right = vectors.T @ (y - mean_y)
        for alpha, values in zip(alphas, parts):
            values[:, role] = softmax(mean_y + (left / (np.maximum(eigenvalues, 0) + alpha)) @ right, axis=1)
    return parts


def profile_scores(truth, prediction):
    valid = truth.sum(1) > 0
    if not valid.any():
        return None
    actual = truth[valid] / truth[valid].sum(1, keepdims=True)
    predicted = np.maximum(prediction[valid], 1e-30)
    cross_entropy = -(actual * np.log(predicted)).sum(1)
    entropy = -(actual * np.log(np.maximum(actual, 1e-30))).sum(1)
    order = np.argsort(-predicted, axis=1, kind='stable')
    result = dict(drug_roles=int(valid.sum()), cross_entropy=float(cross_entropy.mean()),
                  kl=float((cross_entropy - entropy).mean()))
    for k in (5, 10):
        top = np.take_along_axis(actual, order[:, :k], axis=1)
        result[f'top{k}_event_recall'] = float(((top > 0).sum(1) / (actual > 0).sum(1)).mean())
        result[f'top{k}_mass'] = float(top.sum(1).mean())
    return result


def nearest_profiles(frame, query, train_drugs, counts, global_prior):
    nearest = frame.drop_duplicates('drug').set_index('drug').loc[query].nearest_training_drug
    lookup = {name: i for i, name in enumerate(train_drugs)}
    selected = counts[nearest.map(lookup)]
    return np.where(selected.sum(-1, keepdims=True) > 0, normalize_counts(selected), global_prior)


def select_weight(logits, adjustment, y, grid, transform):
    candidates = [(float(weight), macro_f1(transform(logits, adjustment, weight), y)) for weight in grid]
    return max(candidates, key=lambda pair: (pair[1], -pair[0]))[0], dict(candidates)


def profile_probe(model, collate, train, inner, inner_val, test, test_frame, inner_frame,
                  fingerprints, logits, inner_logits, seed, comparison, batch):
    test_drugs, truth = cold_counts(test, test_frame)
    val_drugs, val_truth = cold_counts(inner_val, inner_frame)
    inner_drugs, inner_counts = profiles(inner)
    train_drugs, outer_counts = profiles(train)
    t_idx, t_role = cold_offsets(test_frame, test_drugs)
    v_idx, v_role = cold_offsets(inner_frame, val_drugs)
    y_test, y_val = test.Y.to_numpy(), inner_val.Y.to_numpy()
    inner_prior = normalize_counts(np.bincount(inner.Y, minlength=86))
    outer_prior = normalize_counts(np.bincount(train.Y, minlength=86))

    # Reserved oracle arm. The current event is subtracted before smoothing every row.
    loo = truth[t_idx, t_role].copy()
    loo[np.arange(len(test)), y_test] -= 1
    if (loo < 0).any():
        raise ValueError('LOO counts are misaligned')
    for weight in (*LAMBDAS, 4.):
        comparison.add('C1-a', f'loo_oracle_{weight:g}', logits + weight * np.log(normalize_counts(loo)),
                       weight=weight, selection='diagnostic test sweep only')

    all_drugs = sorted(set(train_drugs) | set(test_drugs))
    if set(val_drugs) & set(inner_drugs) or set(test_drugs) & set(train_drugs):
        raise ValueError('Cold profile subjects overlap fitted reference drugs')
    indices = {drug: i for i, drug in enumerate(all_drugs)}
    morgan = np.stack([np.asarray(fingerprints[drug], dtype=np.float64) for drug in all_drugs])
    standalone = standalone_features(model, collate, all_drugs, min(batch, 128)).astype(np.float64)

    def subset(x, names):
        return x[[indices[drug] for drug in names]]

    records, tuning = [], {}
    families = {
        'global': (np.broadcast_to(inner_prior, val_truth.shape), np.broadcast_to(outer_prior, truth.shape)),
        'tanimoto_nn': (nearest_profiles(inner_frame, val_drugs, inner_drugs, inner_counts, inner_prior),
                        nearest_profiles(test_frame, test_drugs, train_drugs, outer_counts, outer_prior)),
    }
    alphas = (.001, .01, .1, 1., 10.)
    for name, x in [('morgan', morgan), ('standalone', standalone)]:
        validation = ridge_profiles(subset(x, inner_drugs), inner_counts, subset(x, val_drugs), alphas)
        tuning[name] = {}
        # The combined role predictor and the role-agnostic control select their own regularization.
        choices = []
        for channel, roles in [('role', slice(0, 2)), ('agnostic', slice(2, 3))]:
            scores = [profile_scores(val_truth[:, roles].reshape(-1, 86),
                                     p[:, roles].reshape(-1, 86))['cross_entropy'] for p in validation]
            selected = int(np.argmin(scores))
            tuning[name][channel] = dict(alpha=alphas[selected], validation_ce=dict(zip(alphas, scores)))
            choices.append(selected)
        chosen = sorted(set(choices))
        fitted = dict(zip(chosen, ridge_profiles(subset(x, train_drugs), outer_counts, subset(x, test_drugs),
                                                [alphas[i] for i in chosen])))
        condition, agnostic = choices
        vp, tp = validation[condition].copy(), fitted[condition].copy()
        vp[:, 2] = validation[agnostic][:, 2]
        tp[:, 2] = fitted[agnostic][:, 2]
        families[name] = vp, tp

    groups = test_frame.drop_duplicates('drug').set_index('drug').loc[test_drugs].group.to_numpy()
    for name, (vp, tp) in families.items():
        for group in ('All', 'G1', 'G2', 'G3'):
            mask = np.ones(len(test_drugs), dtype=bool) if group == 'All' else groups == group
            for role, roles in [('Head', [0]), ('Tail', [1]), ('Pooled roles', [0, 1]), ('Agnostic', [2])]:
                result = profile_scores(truth[mask][:, roles].reshape(-1, 86), tp[mask][:, roles].reshape(-1, 86))
                if result:
                    records.append(dict(seed=seed, model=name, group=group, role=role, **result))
            # Evaluate the ablation on the same role-specific labels.
            result = profile_scores(truth[mask, :2].reshape(-1, 86), np.repeat(tp[mask, 2], 2, axis=0))
            if result:
                records.append(dict(seed=seed, model=name, group=group, role='Agnostic on pooled roles', **result))
        controls = [('global', vp[v_idx, 2], tp[t_idx, 2])] if name == 'global' else [
            ('role', vp[v_idx, v_role], tp[t_idx, t_role]), ('agnostic', vp[v_idx, 2], tp[t_idx, 2])]
        for label, v, t in controls:
            weight, scores = select_weight(inner_logits, np.log(v), y_val, LAMBDAS,
                                           lambda x, p, w: x + w * p)
            arm = name if name == 'global' else f'{name}_{label}'
            comparison.add('C1-b', arm, logits + weight * np.log(t), weight=weight, selection='inner-cold-val')
            tuning.setdefault('lambda', {})[arm] = dict(weight=weight, validation_f1=scores)
    return dict(profile_metrics=records, tuning=tuning)


def direction_probe(model, collate, train, inner_val, test, frame, logits, inner_logits, batch, comparison):
    y = test.Y.to_numpy()
    reversed_test = infer(model, collate, test, batch, reverse=True)
    reversed_val = infer(model, collate, inner_val, batch, reverse=True)
    gamma, validation = select_weight(inner_logits, reversed_val, inner_val.Y.to_numpy(), GAMMAS,
                                      lambda x, r, g: x - g * r)
    comparison.add('C2-b', 'antisymmetric', logits - gamma * reversed_test,
                   weight=gamma, selection='inner-cold-val')
    pred, rev = logits.argmax(1), reversed_test.argmax(1)
    collision = pred == rev
    event_sets = test.groupby(['ID1', 'ID2']).Y.agg(frozenset).to_dict()
    reverse_labels = [event_sets.get((t, h), frozenset()) for h, t in zip(test.ID1, test.ID2)]
    reverse_exists = np.array([bool(x) for x in reverse_labels])
    labeled_reverse = np.array([bool(x - {label}) for x, label in zip(reverse_labels, y)])
    true_collision = np.array([label in x for x, label in zip(reverse_labels, y)])
    slices = row_groups(frame)
    slices['Observed reverse different label'] = labeled_reverse
    collision_records = []
    for group, mask in slices.items():
        covered = mask & reverse_exists
        collision_records.append(dict(
            group=group, rows=int(mask.sum()), collision_rate=float(collision[mask].mean()) if mask.any() else None,
            observed_reverse_rows=int(covered.sum()),
            observed_real_same_event=float(true_collision[covered].mean()) if covered.any() else None))
    dual = dict(rows=int(labeled_reverse.sum()))
    if labeled_reverse.any():
        dual.update(forward_accuracy=float((pred[labeled_reverse] == y[labeled_reverse]).mean()),
                    reverse_accuracy=float(np.mean([r in (x - {label}) for r, x, label in
                                                   zip(rev[labeled_reverse],
                                                       (v for v, m in zip(reverse_labels, labeled_reverse) if m),
                                                       y[labeled_reverse])])),
                    both_accuracy=float(np.mean([p == label and r in (x - {label}) for p, r, x, label in
                                                 zip(pred[labeled_reverse], rev[labeled_reverse],
                                                     (v for v, m in zip(reverse_labels, labeled_reverse) if m),
                                                     y[labeled_reverse])])))
        selection = labeled_reverse
        p = softmax(logits[selection], axis=1)
        targets = y[selection]
        cls = np.unique(targets)
        dual['forward_macro_f1'] = macro_f1(logits[selection], targets)
        dual['forward_macro_ap'] = float(average_precision_score(targets[:, None] == cls, p[:, cls], average='macro'))

    drugs, counts = profiles(train)
    partner_idx = frame.partner.map({drug: i for i, drug in enumerate(drugs)}).to_numpy()
    partner_role = frame.cold_role.eq('head').to_numpy(dtype=int)
    partner_counts = counts[partner_idx, partner_role]
    exists = partner_counts.sum(1) > 0
    top = partner_counts.argmax(1)
    ties = (partner_counts == partner_counts.max(1, keepdims=True)).sum(1) > 1
    shortcut = []
    for group, mask in row_groups(frame).items():
        for kind, split in [('matches', exists & (top == y)), ('deviates', exists & (top != y)),
                            ('missing_train_role', ~exists)]:
            selected = split & mask
            errors = selected & (pred != y)
            shortcut_row = dict(group=group, category=kind, rows=int(selected.sum()),
                                ties=int((selected & ties & exists).sum()), errors=int(errors.sum()),
                                accuracy=float((pred[selected] == y[selected]).mean()) if selected.any() else None)
            if kind == 'deviates' and selected.any():
                shortcut_row.update(top1_error_per_row=float((pred[selected] == top[selected]).mean()),
                                    top1_error_among_errors=float((pred[errors] == top[errors]).mean())
                                    if errors.any() else None)
            shortcut.append(shortcut_row)
    return dict(gamma=gamma, validation_f1=validation, collisions=collision_records,
                bidirectional_different_event=dual, partner_shortcut=shortcut)


def gini(values, *, active_only=False):
    if active_only:
        values = values[values > 0]
    x = np.sort(values)
    if x.sum() == 0:
        return None
    n = len(x)
    return float(2 * (np.arange(1, n + 1) @ x) / (n * x.sum()) - (n + 1) / n)


def coverage_probe(train, test, frame, logits, seed):
    drugs, counts = profiles(train)
    y, predicted = test.Y.to_numpy(), logits.argmax(1)
    event_counts = np.bincount(train.Y, minlength=86)
    role_metrics = {}
    for key in ('All', 'Head-cold', 'Tail-cold'):
        mask = row_groups(frame)[key]
        role_metrics[key] = distribution_metrics(y[mask], predicted[mask])
    result = []
    for event in CLASSES:
        row = dict(seed=seed, event=int(event + 1), pair_count=int(event_counts[event]), train_drugs=len(drugs))
        for k, role in enumerate(('head', 'tail')):
            n = counts[:, k, event]
            row.update({f'distinct_{role}_drugs': int((n > 0).sum()),
                        f'effective_{role}': float(n.sum() ** 2 / (n @ n)),
                        f'gini_{role}': gini(n), f'gini_active_{role}': gini(n, active_only=True)})
        for name, (support, f1, recall) in role_metrics.items():
            group = name.lower().replace('-', '_')
            row.update({f'{group}_support': int(support[event]),
                        f'{group}_f1': float(f1[event]) if support[event] else None,
                        f'{group}_recall': float(recall[event]) if support[event] else None})
        result.append(row)
    return result


def decoder_sources():
    hdn = Path(__file__).with_name('layers.py')
    sa = SA_DDI / 'model.py'
    candidates = [
        SA_DDI.parents[2] / 'ColdDDI-NeurIPS2026-main/ColdDDI-NeurIPS2026-main/coldddi/baselines/ssi_ddi/layers.py',
        *ROOT.glob('save/**/ssi_ddi/layers.py'),
        *ROOT.glob('save/**/*SSI*/layers.py'),
        *ROOT.parent.parent.glob('code/ssi_ddi_repro/upstream/**/layers.py'),
        *SA_DDI.parents[2].glob('ColdDDI*/**/coldddi/baselines/ssi_ddi/layers.py'),
    ]

    def methods(path):
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        return {node.name: next(method for method in node.body if isinstance(method, ast.FunctionDef)
                                and method.name == 'forward')
                for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name in ('CoAttentionLayer', 'RESCAL')}

    own = methods(hdn)
    references = []
    for path in sorted(set(candidates)):
        try:
            other = methods(path)
        except (OSError, SyntaxError, StopIteration, UnicodeError):
            continue
        if own.keys() == other.keys():
            references.append(dict(path=str(path), sha256=sha(path), lines={k: n.lineno for k, n in other.items()},
                                   forward_ast_identical={k: ast.dump(own[k]) == ast.dump(other[k]) for k in own}))
    sa_tree = ast.parse(sa.read_text(encoding='utf-8-sig'))
    sa_class = next(node for node in sa_tree.body if isinstance(node, ast.ClassDef) and node.name == 'SA_DDI')
    return dict(hdn=dict(path=str(hdn), sha256=sha(hdn), lines={k: n.lineno for k, n in own.items()}),
                ssi=references, sa=dict(path=str(sa), sha256=sha(sa), class_line=sa_class.lineno,
                                        methods={n.name: n.lineno for n in sa_class.body
                                                 if isinstance(n, ast.FunctionDef)}))


def run_seed(parts, model, meta, collate, base, fingerprints, sizes, readout):
    start = perf_counter()
    seed, batch = meta['seed'], meta['batch']
    train, warm, test = parts
    test_frame, _ = group_test_drugs(train, test, fingerprints, sizes)
    inner, _, inner_val, inner_audit = make_inner_split(train, warm, test, seed)
    observed = drug_ids(inner)
    held = set(inner_audit['inner_cold_drugs'])
    one_observed = ((inner_val.ID1.isin(observed) & inner_val.ID2.isin(held)) |
                    (inner_val.ID2.isin(observed) & inner_val.ID1.isin(held)))
    inner_audit['excluded_partner_absent_from_inner_train'] = int((~one_observed).sum())
    inner_val = inner_val[one_observed]
    inner_audit['probe_validation_rows'] = len(inner_val)
    inner_audit['probe_validation_sha256'] = hashlib.sha256(inner_val.index.to_numpy(dtype='<i8').tobytes()).hexdigest()
    inner_frame, _ = group_test_drugs(inner, inner_val, fingerprints, sizes)
    comparison = Comparisons(seed, train, test, test_frame, base)
    result = dict(seed=seed, inner_split=inner_audit,
                  groups={k: (CLASSES[v] + 1).tolist() for k, v in comparison.classes.items()})
    note(f'Seed {seed}: B1 geometry and inter-view interventions')
    result['B1-a'] = geometry(model, collate, test, batch, seed)
    with zero_interaction(model):
        comparison.add('B1-b', 'inter_zero', infer(model, collate, test, batch))
    shuffled, duplicate_rate = shuffled_interaction(model, collate, test, batch, seed)
    comparison.add('B1-b', 'inter_partner_shuffle', shuffled)
    result['B1-b'] = dict(same_drug_after_row_derangement=duplicate_rate)
    note(f'Seed {seed}: B2 spectra and scores')
    spectrum, pca, mixtures = relations(model, comparison.classes)
    warm_scores, _, _, _ = rescore(model, collate, warm, batch, mixtures)
    selected = max(warm_scores, key=lambda key: macro_f1(warm_scores[key], warm.Y.to_numpy()))
    scores, raw_att, unit_att, features = rescore(
        model, collate, test, batch, {**pca, selected: mixtures[selected]},
        capture=True, collect_readout=readout)
    for arm, logits in scores.items():
        is_pca = arm.startswith('pca_')
        comparison.add('B2-b', arm, logits, selection='fixed rank sweep' if is_pca else 'warm-val',
                       weight=None if is_pca else float(arm.removeprefix('tail_mix_')))
    del scores
    result['B2-a'] = scale_stats(raw_att, base, unit_att)
    comparison.add('B2-a', 'unit_l1_attention', unit_att, selection='scale sensitivity only')
    result['B2-b'] = dict(**spectrum, selected=selected,
                          validation_f1={key: macro_f1(value, warm.Y.to_numpy()) for key, value in warm_scores.items()})
    if readout:
        note(f'Seed {seed}: B1-c frozen readouts')
        result['B1-c'] = fit_readouts(model, collate, train, warm, test, features, batch, seed, comparison)
        del features
    note(f'Seed {seed}: C1 priors')
    inner_logits = infer(model, collate, inner_val, batch)
    result['C1'] = profile_probe(model, collate, train, inner, inner_val, test, test_frame, inner_frame,
                                 fingerprints, base, inner_logits, seed, comparison, batch)
    note(f'Seed {seed}: C2 direction / C3 coverage')
    result['C2'] = direction_probe(model, collate, train, inner_val, test, test_frame, base, inner_logits,
                                   batch, comparison)
    result['C3'] = coverage_probe(train, test, test_frame, base, seed)
    result['metrics'] = comparison.rows
    result['seconds'] = perf_counter() - start
    return result


def measure(out, resume=False):
    out.mkdir(parents=True, exist_ok=resume)
    rows, collate, split_fn, compute = data()
    gate, base = baseline_gate(rows, collate, split_fn, compute)
    if (out / 'baseline.json').exists():
        archived = read(out / 'baseline.json')
        for old, new in zip(archived['seeds'], gate['seeds']):
            for key in ('checkpoint_sha256', 'split_sha256', 'model_args', 'batch'):
                if old[key] != new[key]:
                    raise ValueError(f'Cannot resume with a different {key}')
    else:
        write(out / 'baseline.json', gate)
    if not (out / 'source-boundary.json').exists():
        write(out / 'source-boundary.json', decoder_sources())
    fingerprints, sizes = chemistry(drug_ids(rows))
    readout = True
    for seed in SEEDS:
        path = out / f'seed-{seed}.json'
        if path.exists():
            if seed == 42:
                readout = read(path)['B1-c']['seconds'] < 180
            continue
        parts, model, meta = load_seed(rows, split_fn, seed)
        result = run_seed(parts, model, meta, collate, base[seed], fingerprints, sizes, readout)
        if seed == 42:
            readout = result['B1-c']['seconds'] < 180
        write(out / f'seed-{seed}.json', result)
        note(f"Seed {seed} completed in {result['seconds']:.1f}s")


def coverage_regressions(rows):
    from scipy.stats import t as student

    details = []
    events = pd.DataFrame(rows)
    for kind in ('effective', 'distinct'):
        for role in ('head', 'tail'):
            count = f'effective_{role}' if kind == 'effective' else f'distinct_{role}_drugs'
            for group in ('all', f'{role}_cold'):
                for outcome in ('f1', 'recall'):
                    score = f'{group}_{outcome}'
                    design = events[['seed', 'event', 'pair_count', count, score]].dropna().copy()
                    design['log_pairs'] = np.log(design.pair_count)
                    design['log_coverage'] = np.log(design[count])
                    # Average repeated observations by event before the pooled significance test.
                    pooled = design.groupby('event')[['log_pairs', 'log_coverage', score]].mean()
                    for seed, data in [('mean_by_event', pooled), *design.groupby('seed')]:
                        y = data[score].to_numpy()
                        reduced = np.column_stack((np.ones(len(data)), data.log_pairs))
                        coverage = data.log_coverage.to_numpy()
                        full = np.column_stack((reduced, coverage))
                        beta = np.linalg.lstsq(full, y, rcond=None)[0]
                        reduced_resid = y - reduced @ np.linalg.lstsq(reduced, y, rcond=None)[0]
                        resid = y - full @ beta
                        rss = resid @ resid
                        total = ((y - y.mean()) ** 2).sum()
                        df = len(y) - full.shape[1]
                        errors = np.sqrt((rss / df) * np.diag(np.linalg.inv(full.T @ full)))
                        t = beta / errors
                        p = 2 * student.sf(np.abs(t), df)
                        residual_coverage = coverage - reduced @ np.linalg.lstsq(reduced, coverage, rcond=None)[0]
                        partial = np.corrcoef(reduced_resid, residual_coverage)[0, 1]
                        details.append(dict(seed=seed, subgroup=group, coverage_role=role, coverage=kind,
                                            outcome=outcome, n=len(y), df=df, intercept=float(beta[0]),
                                            intercept_t=float(t[0]), intercept_p=float(p[0]),
                                            pair_beta=float(beta[1]), pair_t=float(t[1]), pair_p=float(p[1]),
                                            coverage_beta=float(beta[2]), coverage_t=float(t[2]),
                                            coverage_p=float(p[2]), partial_r=float(partial),
                                            r2=float(1 - rss / total),
                                            delta_r2=float((reduced_resid @ reduced_resid - rss) / total)))
    for kind in ('effective', 'distinct'):
        pooled = sorted((row for row in details if row['seed'] == 'mean_by_event' and row['coverage'] == kind),
                        key=lambda row: row['coverage_p'])
        adjusted = 1.
        for i in range(len(pooled)-1, -1, -1):
            adjusted = min(adjusted, pooled[i]['coverage_p'] * len(pooled) / (i + 1))
            pooled[i]['coverage_q_bh'] = adjusted
    return details


def csv_table(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        pd.DataFrame(rows).to_csv(handle, index=False)


def joined(seeds, *path):
    records = []
    for result in seeds:
        value = result
        for key in path:
            value = value[key]
        records.extend({'seed': result['seed'], **row} for row in value)
    return records


def pct(value):
    return '—' if pd.isna(value) else f'{100*value:.2f}'


def signed(value):
    return '—' if pd.isna(value) else f'{100*value:+.2f}'


def markdown_table(columns, rows):
    return ['| ' + ' | '.join(columns) + ' |',
            '| ' + ' | '.join(['---'] * len(columns)) + ' |',
            *['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows]]


def write_summary(out, baseline, sources, seeds, aggregate, geometry_rows, profile_rows,
                  collision_rows, shortcut_rows, regressions):
    def point(probe, arm, group='All'):
        return aggregate[(aggregate.probe == probe) & (aggregate.arm == arm) & (aggregate.group == group)].iloc[0]

    def delta(probe, arm, group='All'):
        row = point(probe, arm, group)
        return f"{signed(row.delta_f1)} / {signed(row.delta_ap)}"

    def section(title, body):
        lines.extend(['', f'## {title}', '', *body])

    lines = ['# Iteration V2 冻结 HDN-DDI 存在性探针', '',
             f"三种子基线 Macro-F1 **{pct(baseline['mean']['F1'])}%**，Macro-AP **{pct(baseline['mean']['AUPR'])}%**。"
             '每颗种子的逐行预测类别与归档一致。六块 inter_self_loops=False，reuse_self_loops=True。',
             '',
             'Δ 为同种子相减后取均值，单位为百分点。Macro-AP 基于 softmax 概率。'
             'G1/G2/G3 按最近训练药 Morgan Tanimoto 的 0.60、0.40 阈值划分，子群宏平均仅含正样本类别。'
             'Head/Middle/Tail 按外层训练类别计数的 75%、25% 分位数划分，保留全测试行计类别误报和 AP。',
             '',
             'B1-c 的 epoch 与 B2 插值强度由归档 warm-val 选择。C1-b 与 C2-b 使用外层 train 划出的 inner-cold-val。'
             '冻结骨干已见过 inner-cold-val 的训练记录，内层分割阻断新拟合剖面模型的药物重叠。'
             '评估以外层冷药测试为准。C1-a oracle 单独使用测试标签诊断。C1 的配对差值以同为 float64 的零权重对照为基准，消除近并列概率的精度差异。']
    section('基线门槛', markdown_table(['Seed', '测试行', 'Macro-F1 %', 'Macro-AP %', '概率最大偏差'],
            [(r['seed'], r['rows']['test'], pct(r['metrics']['F1']), pct(r['metrics']['AUPR']),
              f"{r['max_probability_error']:.3g}") for r in baseline['seeds']]))

    geo = pd.DataFrame(geometry_rows).groupby('position', sort=False).mean(numeric_only=True)
    heads = aggregate[(aggregate.probe == 'B1-c') & (aggregate.group == 'All')]
    h = {r.arm: r for r in heads.itertuples()}
    b, e, a, c, d = (h[name] for name in ('b_virtual_brics', 'e_virtual_matched', 'a_virtual',
                                          'c_shallow_brics', 'd_final_brics'))
    b1 = (b.f1 > e.f1 and b.ap > e.ap and c.f1 > d.f1 and c.ap > d.ap
          and abs(e.f1-a.f1) < .005 and abs(e.ap-a.ap) < .005)
    section('B1 · 跨药交互与 BRICS 读出', [
        '每个种子固定抽样 2,000 个测试对。中心化使用同一层所有采样 BRICS 节点的均值。'
        'MAD 是原始余弦距离均值。归一化注意力熵按接收片段与注意力头平均，仅纳入有至少两条入边的位置。',
        '',
        *markdown_table(['位置', 'raw cosine', 'centered cosine', '有效秩', 'MAD', '归一化交互熵'],
                        [(idx, f'{r.raw_cosine:.4f}', f'{r.centered_cosine:.4f}', f'{r.effective_rank:.2f}',
                          f'{r.mad:.4f}', f'{r.inter_entropy_normalized:.4f}' if pd.notna(r.inter_entropy_normalized) else '—')
                         for idx, r in geo.iterrows()]),
        '',
        f"交互置零的 ΔF1 / ΔAP 为 **{delta('B1-b', 'inter_zero')}**，"
        f"搭档置换为 **{delta('B1-b', 'inter_partner_shuffle')}**。"
        '置换保留接收药结构，每层重新连接同批源药的 BRICS。种子 JSON 保存药物重复导致的同药替换比例。',
        '',
        *markdown_table(['读出', '种子数', 'F1 %', 'AP %', 'ΔF1 vs 冻结 HDN'],
                        [(r.arm, r.seeds, pct(r.f1), pct(r.ap), signed(r.delta_f1)) for r in heads.itertuples()]),
        '',
        f"拼接 BRICS 相对严格等参数虚拟头的 ΔF1 / ΔAP 为 **{signed(b.f1-e.f1)} / {signed(b.ap-e.ap)}**，"
        f"浅层相对末层为 **{signed(c.f1-d.f1)} / {signed(c.ap-d.ap)}**。"
        f"{'联合假设达到判据。' if b1 else '联合假设未达到判据。'}"
        '判据要求拼接胜等参头、浅层胜末层，两项均同时比较 F1 和 AP，且等参虚拟头与常规虚拟头两项差值均小于 0.50 pp。',
        f"seed 42 的特征提取和五头训练用时 {seeds[0]['B1-c']['seconds']:.1f} 秒，后续种子采用 180 秒门槛。"])
    ssi = next((r for r in sources['ssi'] if all(r['forward_ast_identical'].values())), None)
    pca = [point('B2-b', f'pca_{k}') for k in (8, 16, 24, 32, 48)]
    mixed = point('B2-b', 'tail_mix_validation_selected')
    section('B2 · RESCAL 谱和 CoAttention 幅值', [
        f"RESCAL 占模型参数 {pct(seeds[0]['B2-b']['fraction'])}%。单类有效秩 Head / Middle / Tail 均值为 "
        + ' / '.join(f"{np.mean([r['B2-b']['mean_ranks'][k] for r in seeds]):.2f}" for k in ('Head', 'Middle', 'Tail')) + '。',
        '',
        *markdown_table(['Seed', 'abs(e) 中位数', 'abs(e) P95', 'abs(e) max', '负值 %', 'L1 中位数', 'logit SD 中位数',
                         '单位 L1 logit SD 中位数'],
                        [(r['seed'], f"{r['B2-a']['absolute']['median']:.3f}", f"{r['B2-a']['absolute']['q95']:.3f}",
                          f"{r['B2-a']['absolute']['max']:.3f}", pct(r['B2-a']['negative_fraction']),
                          f"{r['B2-a']['attention_l1']['median']:.3f}", f"{r['B2-a']['logits_sd']['median']:.3f}",
                          f"{r['B2-a']['unit_l1_logits_sd']['median']:.3f}") for r in seeds]),
        '',
        *markdown_table(['干预', '解释方差 %', 'ΔF1', 'ΔAP', 'ΔTail Recall'],
                        [(r.arm, pct(np.mean([s['B2-b']['explained_variance'][r.arm.split('_')[-1]] for s in seeds])),
                          signed(r.delta_f1), signed(r.delta_ap), signed(point('B2-b', r.arm, 'Tail').delta_recall))
                         for r in pca] +
                        [('验证选尾类插值', '—', signed(mixed.delta_f1), signed(mixed.delta_ap),
                          signed(point('B2-b', mixed.arm, 'Tail').delta_recall))]),
        '',
        '尾类插值 λ 为 ' + '、'.join(f"{r['seed']}={r['B2-b']['selected'].split('_')[-1]}" for r in seeds) + '。'
        'PCA 对原始权重中心化并投影，随后加回均值及逐类 L2 归一化。插值作用域为评分用的单位范数矩阵。',
        f"单位 L1 权重的 ΔF1 / ΔAP 为 **{delta('B2-a', 'unit_l1_attention')}**。"
        '此干预量化了幅值作用。训练时是否被迫增长需要训练期对照。',
        (f"本地 SSI-DDI 源码 {Path(ssi['path']).parent.name}/layers.py 的 CoAttention.forward 和 RESCAL.forward "
         '去注释语法树均与 HDN 相同。' if ssi else '本地 SSI-DDI 证据未同时匹配两段 forward。')
        + ' SA-DDI 使用对侧分子条件化节点注意力和关系向量评分。HDN 的架构边界在于分层 BRICS 图、跨药片段交互、'
        '块内融合和逐层虚拟分子节点读出。HDN 的全类 RESCAL 评分使用等价张量收缩。'])
    pp = pd.DataFrame(profile_rows)
    pp = pp[(pp.group == 'G3') & (pp.role == 'Pooled roles')].groupby('model').mean(numeric_only=True)
    oracle = aggregate[aggregate.probe == 'C1-a']
    oracle_rows = []
    for group in ('All', 'G1', 'G2', 'G3', 'Tail'):
        subset = oracle[oracle.group == group]
        f1 = subset.loc[subset.delta_f1.idxmax()]
        ap = subset.loc[subset.delta_ap.idxmax()]
        oracle_rows.append((group, signed(f1.delta_f1), f1.arm.split('_')[-1], signed(ap.delta_ap), ap.arm.split('_')[-1]))
    inject = aggregate[(aggregate.probe == 'C1-b') & (aggregate.group == 'All')]
    passing = []
    for model in ('morgan', 'standalone'):
        role = point('C1-b', f'{model}_role', 'G3')
        agnostic = point('C1-b', f'{model}_agnostic', 'G3')
        p = pp.loc[model]
        controls = pp.loc[['global', 'tanimoto_nn']]
        if ((p.cross_entropy < controls.cross_entropy).all() and
                (p.top5_event_recall > controls.top5_event_recall).all() and
                role.delta_f1 > 0 and role.delta_ap > 0 and role.f1 > agnostic.f1 and role.ap > agnostic.ap):
            passing.append(model)
    section('C1 · 角色事件剖面与外层冷药注入', [
        *markdown_table(['LOO oracle', '最佳 ΔF1', 'λ', '最佳 ΔAP', 'λ'], oracle_rows), '',
        'Oracle 从同一冷药同角色计数中减去当前记录的真实事件，再以 ε=0.01 平滑。'
        '这里报告三种子平均的测试扫描结果，各子群和指标各自取峰值。', '',
        *markdown_table(['G3 剖面', 'Top-5 事件召回 %', 'Top-10 事件召回 %', 'KL', '交叉熵'],
                        [(name, pct(row.top5_event_recall), pct(row.top10_event_recall), f'{row.kl:.3f}',
                          f'{row.cross_entropy:.3f}') for name, row in pp.iterrows()]), '',
        *markdown_table(['冻结 logit 注入', 'F1 / AP %', 'ΔF1 / ΔAP', 'G1 ΔF1 / ΔAP', 'G2 ΔF1 / ΔAP',
                         'G3 ΔF1 / ΔAP', 'ΔTail Recall'],
                        [(r.arm, f'{pct(r.f1)} / {pct(r.ap)}', f'{signed(r.delta_f1)} / {signed(r.delta_ap)}',
                          *(delta('C1-b', r.arm, group) for group in ('G1', 'G2', 'G3')),
                          signed(point('C1-b', r.arm, 'Tail').delta_recall)) for r in inject.itertuples()]), '',
        ('通过 G3 端到端判据的结构预测器有 ' + '、'.join(passing) + '。' if passing else
         '两个结构预测器均未通过 G3 端到端判据。')
        + '判据要求剖面交叉熵和 Top-5 胜过两项对照，并要求角色注入在 G3 的 F1/AP 均提升且均胜相应无角色对照。'])
    collisions = pd.DataFrame(collision_rows).groupby('group', sort=False).agg(
        rows=('rows', 'sum'), collision=('collision_rate', 'mean'), real=('observed_real_same_event', 'mean'),
        observed=('observed_reverse_rows', 'sum'))
    shortcuts = pd.DataFrame(shortcut_rows)
    shortcuts = shortcuts[shortcuts.group == 'All'].groupby('category').agg(
        rows=('rows', 'sum'), accuracy=('accuracy', 'mean'), top1_error_per_row=('top1_error_per_row', 'mean'),
        top1_error_among_errors=('top1_error_among_errors', 'mean'))
    section('C2 · 有向碰撞与搭档主导事件', [
        *markdown_table(['分组', '记录数', '预测碰撞 %', '有标注反向的记录数', '真实同事件 %'],
                        [(k, int(r.rows), pct(r.collision), int(r.observed), pct(r.real))
                         for k, r in collisions.iterrows()]), '',
        *markdown_table(['冷药角色', '原 F1 / AP %', '反对称 ΔF1 / ΔAP'],
                        [(role, f"{pct(point('HDN', 'baseline', role).f1)} / {pct(point('HDN', 'baseline', role).ap)}",
                          delta('C2-b', 'antisymmetric', role)) for role in ('All', 'Head-cold', 'Tail-cold')]), '',
        'γ 选择为 ' + '、'.join(f"{r['seed']}={r['C2']['gamma']:g}" for r in seeds) + '。',
        '双向异标子集的正向准确率、反向命中率、双向均命中率为 '
        + ' / '.join(pct(np.mean([r['C2']['bidirectional_different_event'][key] for r in seeds]))
                     for key in ('forward_accuracy', 'reverse_accuracy', 'both_accuracy')) + '%。', '',
        *markdown_table(['搭档角色 Top-1', '行数', '准确率 %', '误判 Top-1 占组内记录 %', '占组内错误 %'],
                        [(name, int(r.rows), pct(r.accuracy), pct(r.top1_error_per_row), pct(r.top1_error_among_errors))
                         for name, r in shortcuts.iterrows()]), '',
        '预测碰撞和搭档分组是关联诊断。反向扣分的可用空间以外层测试配对差值为准。'])
    primary = [r for r in regressions if r['seed'] == 'mean_by_event' and r['coverage'] == 'effective']
    significant = [r for r in primary if r['coverage_q_bh'] < .05]
    section('C3 · 控制记录数后的有效药物覆盖', [
        *markdown_table(['评价集', '角色', '指标', '类数', '覆盖 β', 't', 'p', 'BH q', '偏相关', 'ΔR²'],
                        [(r['subgroup'], r['coverage_role'], r['outcome'], r['n'], f"{r['coverage_beta']:+.3f}",
                          f"{r['coverage_t']:+.2f}", f"{r['coverage_p']:.3g}", f"{r['coverage_q_bh']:.3g}",
                          f"{r['partial_r']:+.3f}", f"{r['delta_r2']:.4f}") for r in primary]), '',
        f"八项主检验中 {len(significant)} 项通过 BH q<0.05。"
        '以类别为观测单位，跨种子先平均同类表现及对数协变量，无测试支持的类从相应回归排除。'
        'CSV 另含逐种子检验及 distinct-drug 敏感性分析。增量 R² 衡量解释量，干预提分尚未测量。'])
    section('结果文件', [
        'metrics.csv 含逐种子配对指标，paired-means.csv 含聚合差值。geometry.csv、profile.csv、collision.csv、'
        'partner-shortcut.csv、coverage.csv、regression.csv、rescal-svd.csv、rescal-pca.csv 与 attention-scale.csv 含探针细节。',
        '种子 JSON 含选参验证值、切分哈希、探针时间及未聚合指标。baseline.json 含检查点和归档验证。'])
    best_pca = max(pca, key=lambda row: row.delta_f1)
    gamma_delta = point('C2-b', 'antisymmetric')
    best_coverage = max(primary, key=lambda row: row['delta_r2'])
    section('进入下一轮的判据', [
        f'- B1 交互破坏的配对下降量衡量跨药信号的依赖。读出新增 BRICS 的空间以相对等参头的 {signed(b.f1-e.f1)} / {signed(b.ap-e.ap)} pp 为准。'
        f'浅层与末层相差 {signed(c.f1-d.f1)} / {signed(c.ap-d.ap)} pp。',
        f'- B2 以 F1 最好的截断 {best_pca.arm} 为例，ΔF1 / ΔAP 为 {signed(best_pca.delta_f1)} / {signed(best_pca.delta_ap)} pp。'
        f'尾类收缩的 ΔTail Recall 为 {signed(point("B2-b", mixed.arm, "Tail").delta_recall)} pp。',
        f'- C1 oracle 全量峰值空间为 F1 {oracle_rows[0][1]}、AP {oracle_rows[0][3]} pp。'
        f'Morgan 角色注入 G3 ΔF1 / ΔAP 为 {delta("C1-b", "morgan_role", "G3")} pp，'
        f'单药 HDN 为 {delta("C1-b", "standalone_role", "G3")} pp。',
        f'- C2 使用验证选择 γ 后，ΔF1 / ΔAP 为 {signed(gamma_delta.delta_f1)} / {signed(gamma_delta.delta_ap)} pp。',
        f'- C3 最强主回归的增量 R² 为 {best_coverage["delta_r2"]:.4f}，BH q 为 {best_coverage["coverage_q_bh"]:.3g}。'])
    with (out / 'summary.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def report(out):
    baseline = read(out / 'baseline.json')
    source_path = out / 'source-boundary.json'
    if not source_path.exists():
        write(source_path, decoder_sources())
    sources = read(source_path)
    seeds = [read(out / f'seed-{seed}.json') for seed in SEEDS]
    metrics = joined(seeds, 'metrics')
    # Profile additions use float64. Subtract the zero-weight control computed at
    # the same precision so near-tie AP differences do not count as treatment effects.
    profile_reference = {(r['seed'], r['group']): r for r in metrics
                         if r['probe'] == 'C1-a' and r['arm'] == 'loo_oracle_0'}
    for row in metrics:
        if row['probe'] in ('C1-a', 'C1-b'):
            reference = profile_reference[row['seed'], row['group']]
            for key in ('f1', 'ap', 'recall'):
                row[f'delta_{key}'] = row[key] - reference[key]
    geometry_rows = joined(seeds, 'B1-a')
    profile_rows = joined(seeds, 'C1', 'profile_metrics')
    collision_rows = joined(seeds, 'C2', 'collisions')
    shortcut_rows = joined(seeds, 'C2', 'partner_shortcut')
    coverage = joined(seeds, 'C3')
    regressions = coverage_regressions(coverage)
    spectral_rows = [
        dict(seed=r['seed'], event=i + 1, event_group=next(key for key, events in r['groups'].items() if i + 1 in events),
             effective_rank=rank)
        for r in seeds for i, rank in enumerate(r['B2-b']['ranks'])]
    scale_rows = [dict(seed=r['seed'], statistic=key, **(value if isinstance(value, dict) else {'value': value}))
                  for r in seeds for key, value in r['B2-a'].items()]
    variance_rows = [dict(seed=r['seed'], components=int(key), cumulative_variance=value)
                     for r in seeds for key, value in r['B2-b']['explained_variance'].items()]
    df = pd.DataFrame(metrics)
    df.loc[df.arm.str.startswith('tail_mix_'), 'arm'] = 'tail_mix_validation_selected'
    aggregate = df.groupby(['probe', 'arm', 'group'], sort=False).agg(
        seeds=('seed', 'nunique'), rows=('rows', 'sum'), f1=('f1', 'mean'), ap=('ap', 'mean'),
        recall=('recall', 'mean'), delta_f1=('delta_f1', 'mean'), delta_ap=('delta_ap', 'mean'),
        delta_recall=('delta_recall', 'mean')).reset_index()
    write_summary(out, baseline, sources, seeds, aggregate, geometry_rows, profile_rows,
                  collision_rows, shortcut_rows, regressions)
    tables = {'metrics': metrics, 'geometry': geometry_rows, 'profile': profile_rows, 'collision': collision_rows,
              'partner-shortcut': shortcut_rows, 'coverage': coverage, 'regression': regressions,
              'rescal-svd': spectral_rows, 'rescal-pca': variance_rows, 'attention-scale': scale_rows,
              'paired-means': aggregate.to_dict('records')}
    for name, rows in tables.items():
        csv_table(out / f'{name}.csv', rows)
    regression_json = [{k: (int(v) if isinstance(v, np.integer) else v) for k, v in row.items()} for row in regressions]
    write(out / 'results.json', dict(baseline=baseline, sources=sources, regressions=regression_json,
                                     paired_means=aggregate.to_dict('records')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--report-only', action='store_true', help='Summarize completed seed JSON files')
    mode.add_argument('--resume', action='store_true', help='Reuse completed seed JSON files after the baseline gate')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if not args.report_only:
            measure(args.out, resume=args.resume)
        report(args.out)


if __name__ == '__main__':
    main()

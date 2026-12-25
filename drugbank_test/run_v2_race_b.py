"""Iteration V2 HDN encoder race on the archived DrugBank-86 single-cold split."""
import argparse
import hashlib
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data
from torch_geometric.utils import scatter, softmax as segment_softmax

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from models import molecular_readout, normalize_graph
from run_v2_existence_probes import (
    CLASSES, SEEDS, class_groups, data, distribution_metrics, frozen_split, geometry,
    read, row_groups, sha, write,
)
from train_ddi86 import GRAPH_BLOB, GRAPH_CACHE, SA_DDI, HDN_DDI, audit_split, make_loader

OUTPUT = Path(__file__).resolve().parents[1] / 'save/ddi86/iteration_v2/race_b'
FAST_OUTPUT = OUTPUT.with_name('race_b_fast')
ARMS = ('b1', 'b2', 'b3', 'b4', 'b5')
FAST_ARMS = ('baseline', 'b2', 'b3', 'b4', 'b5')
MODEL_ARGS = dict(in_features=66, hidd_dim=128, kge_dim=128, rel_total=86,
                  heads_out_feat_params=[64] * 6, blocks_params=[2] * 6,
                  inter_self_loops=False, reuse_self_loops=True)
BUDGET = dict(epochs=50, patience=10, batch_size=128, evaluation_batch_size=512,
              lr=.001, weight_decay=.0005, loss='ce', lr_gamma=.96)
FAST_BUDGET = dict(BUDGET, epochs=30, patience=8, batch_size=256, lr=.0014, lr_gamma=.94)
BASELINE_PARAMS = 1_687_952
SUMMARY_NAMES = ('F1', 'AUPR', 'macro_recall')
PAPERS = {
    'b1': 'https://proceedings.iclr.cc/paper_files/paper/2025/hash/6c473e69ba261200dd595d07494c1a73-Abstract-Conference.html',
    'b2': 'https://proceedings.neurips.cc/paper_files/paper/2024/hash/7e0dc9ccba0f1333be13a3f9dc2b3138-Abstract-Conference.html',
    'b3': 'https://openreview.net/forum?id=otTFPjziiK',
    'b4': 'https://proceedings.iclr.cc/paper_files/paper/2026/hash/dc7e874d3caaa4c5a020c1c80cdfb403-Abstract-Conference.html',
}
DETAILS = {
    'b1': 'Rank-one GraphNormv2 centering with graph RMS scaling on the pool update and learned channel-wise update/initial gates.',
    'b2': 'PSNR-inspired deterministic node gate on previous state, pool update and node type, with learned initial anchoring.',
    'b3': 'Independent directional Q/K/V projections and segmented dot-product attention with node-adaptive residual.',
    'b4': 'Light initial residual and HistoGraph-inspired BRICS history attention before BRICS pooling and gated virtual fusion.',
    'b5': 'Compact directed attention, node-adaptive initial anchoring, and historical BRICS/virtual readout.',
}
FAST_DETAILS = {
    'baseline': 'Original HDN-DDI baseline under the fast protocol.',
    'b2': 'Node-type-dependent interpolation from the previous state to the original pool output; step initialized at 0.85.',
    'b3': 'Replace only the original inter-drug attention with independent directional Q/K/V projections.',
    'b4': 'Original message passing with BRICS history attention, BRICS pooling, and gated virtual-node readout.',
    'b5': 'Same directional inter-drug attention as b3 and the same historical readout as b4.',
}


def say(message):
    print(message, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def logit(value):
    return math.log(value / (1 - value))


class ProjectedGraphNorm(nn.Module):
    """Rank-one GraphNormv2 projection in the constant graph basis, scaled by node RMS."""

    def __init__(self, width):
        super().__init__()
        self.projection = nn.Parameter(torch.full((width,), math.sqrt(.5)))
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, update, graph):
        owner, count = graph.batch, graph.graph_count
        mean = scatter(update, owner, dim=0, dim_size=count, reduce='mean')
        centered = update - mean[owner] * self.projection.square()
        mean_square = scatter(centered.square(), owner, dim=0, dim_size=count, reduce='mean')
        return centered * torch.rsqrt(mean_square[owner] + 1e-5) * self.weight + self.bias


class InitialResidual(nn.Module):
    def __init__(self, width, centered=False):
        super().__init__()
        self.norm = ProjectedGraphNorm(width) if centered else None
        self.update_logit = nn.Parameter(torch.full((width,), logit(.15 if centered else .30)))
        self.initial_logit = nn.Parameter(torch.full((width,), logit(.08)))

    def forward(self, graph, previous, update):
        if self.norm is not None:
            update = self.norm(update, graph)
        return (previous + self.update_logit.sigmoid() * update
                + self.initial_logit.sigmoid() * (graph.initial_state - previous))


class NodeResidual(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.type_embedding = nn.Embedding(3, 8)
        self.gate = nn.Sequential(nn.Linear(2 * width + 8, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        nn.init.normal_(self.gate[-1].weight, std=.01)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([logit(.25), logit(.08)]))

    def forward(self, graph, previous, update):
        types = self.type_embedding(graph.y)
        step, anchor = self.gate(torch.cat((previous, update, types), dim=1)).sigmoid().split(1, dim=1)
        return previous + step * update + anchor * (graph.initial_state - previous)


class DirectedDotAttention(nn.Module):
    """Separate projections for each direction, with PyG-style attention diagnostics."""

    def __init__(self, width, key_dim):
        super().__init__()
        self.key_dim = key_dim
        self.add_self_loops = False
        self.query = nn.ModuleList(nn.Linear(width, 2 * key_dim, bias=False) for _ in range(2))
        self.key_value = nn.ModuleList(nn.Linear(width, 2 * (key_dim + 32), bias=False) for _ in range(2))
        self.bias = nn.Parameter(torch.zeros(2, 64))

    def forward(self, features, edges, direction, return_attention_weights=False):
        source, receiver = features
        src, dst = edges
        q = self.query[direction](receiver).reshape(-1, 2, self.key_dim)
        kv = self.key_value[direction](source).reshape(-1, 2, self.key_dim + 32)
        key, value = kv.split((self.key_dim, 32), dim=-1)
        score = (key[src] * q[dst]).sum(-1) / math.sqrt(self.key_dim)
        weight = segment_softmax(score, dst, num_nodes=len(receiver))
        message = value[src] * F.dropout(weight, p=.3, training=self.training).unsqueeze(-1)
        out = scatter(message, dst, dim=0, dim_size=len(receiver), reduce='sum')
        out = out.flatten(1) + self.bias[direction]
        return (out, (edges, weight)) if return_attention_weights else out


class DirectedInterGraph(nn.Module):
    def __init__(self, width, key_dim):
        super().__init__()
        self.inter = DirectedDotAttention(width, key_dim)

    def forward(self, head, tail, cross):
        h, t = F.elu(head.x), F.elu(tail.x)
        edge = cross.edge_index
        to_tail = self.inter((h, t), edge, 0)
        to_head = self.inter((t, h), edge.flip(0), 1)
        return to_head, to_tail


class HistoryReadout(nn.Module):
    """Attend over each BRICS node's history, then pool and fuse with the virtual node."""

    def __init__(self, width, depth, key_dim):
        super().__init__()
        self.history_query = nn.Linear(width, key_dim, bias=False) if depth else None
        self.history_key = nn.Linear(width, key_dim, bias=False) if depth else None
        self.depth_bias = nn.Parameter(torch.zeros(depth + 1)) if depth else None
        self.fragment_score = nn.Linear(width, 1, bias=False)
        self.fusion = nn.Linear(2 * width, 1)
        nn.init.normal_(self.fusion.weight, std=.01)
        nn.init.constant_(self.fusion.bias, logit(.20))

    def forward(self, graph):
        virtual = molecular_readout(graph)
        fragments = graph.x[graph.brics_mask]
        graph.brics_history.append(fragments)
        if self.history_query is not None:
            history = torch.stack(graph.brics_history, dim=1)
            q = self.history_query(fragments)
            score = (self.history_key(history) * q[:, None]).sum(-1) / math.sqrt(q.shape[-1])
            mix = (score + self.depth_bias).softmax(dim=1)
            fragments = (mix.unsqueeze(-1) * history).sum(1)
        owner = graph.brics_owner
        scores = self.fragment_score(fragments).squeeze(-1)
        weights = segment_softmax(scores, owner, num_nodes=graph.graph_count)
        pooled = scatter(weights[:, None] * fragments, owner, dim=0, dim_size=graph.graph_count, reduce='sum')
        gate = self.fusion(torch.cat((virtual, pooled), dim=1)).sigmoid()
        return virtual + gate * (pooled - virtual)


class RaceBlock(nn.Module):
    def __init__(self, original, arm, depth, width):
        super().__init__()
        self.intraAtt = original.intraAtt
        self.interAtt = DirectedInterGraph(width, 16 if arm == 'b3' else 8) if arm in ('b3', 'b5') else original.interAtt
        self.pool = original.pool
        self.norm = original.norm
        # Preserve the archived parameter accounting, including its unused SAGPooling.
        self.readout = original.readout
        self.residual = (InitialResidual(width, centered=arm == 'b1') if arm in ('b1', 'b4')
                         else NodeResidual(width, 8 if arm == 'b5' else 16))
        self.history_readout = HistoryReadout(width, depth, 4 if arm == 'b5' else 8) if arm in ('b4', 'b5') else None

    def update(self, graph, intra, inter):
        previous = graph.x
        joined = F.elu(normalize_graph(self.norm, graph, torch.cat((intra, inter), dim=1)))
        delta, attention = self.pool(joined, graph.edge_index, return_attention_weights=True)
        graph.x = self.residual(graph, previous, delta)
        vector = self.history_readout(graph) if self.history_readout is not None else molecular_readout(graph)
        return vector, attention

    def forward(self, head, tail, cross):
        intra_h, intra_t = self.intraAtt(head), self.intraAtt(tail)
        inter_h, inter_t = self.interAtt(head, tail, cross)
        h, h_weight = self.update(head, intra_h, inter_h)
        t, t_weight = self.update(tail, intra_t, inter_t)
        return head, tail, h, t, h_weight, t_weight


class RaceHDN(HDN_DDI):
    """HDN's original decoder and entry points with interchangeable encoder blocks."""

    def __init__(self, arm, **kwargs):
        super().__init__(**kwargs)
        self.arm = arm
        self.with_history = arm in ('b4', 'b5')
        width = kwargs['hidd_dim']
        blocks = [RaceBlock(block, arm, depth, width) for depth, block in enumerate(self.blocks)]
        for depth, block in enumerate(blocks):
            setattr(self, f'block{depth}', block)
        self.blocks = blocks

    def _encode_input(self, graph):
        super()._encode_input(graph)
        graph.initial_state = graph.x
        if self.with_history:
            graph.brics_mask = graph.y == 1
            graph.brics_owner = graph.batch[graph.brics_mask]
            graph.brics_history = []


class LightNodeGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.type_embedding = nn.Embedding(3, 8)
        self.step = nn.Sequential(nn.Linear(2 * width + 8, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.normal_(self.step[-1].weight, std=.01)
        nn.init.constant_(self.step[-1].bias, logit(.85))

    def forward(self, graph, previous):
        delta = graph.x - previous
        gate = self.step(torch.cat((previous, delta, self.type_embedding(graph.y)), dim=1)).sigmoid()
        return previous + gate * delta


class FastBlock(nn.Module):
    def __init__(self, block, depth, width, arm):
        super().__init__()
        self.message_passing = block
        self.node_gate = LightNodeGate(width) if arm == 'b2' else None
        self.history_readout = HistoryReadout(width, depth, 8) if arm in ('b4', 'b5') else None

    @property
    def interAtt(self):
        return self.message_passing.interAtt

    @property
    def intraAtt(self):
        return self.message_passing.intraAtt

    @property
    def pool(self):
        return self.message_passing.pool

    def forward(self, head, tail, cross):
        previous_h, previous_t = head.x, tail.x
        head, tail, readout_h, readout_t, w_h, w_t = self.message_passing(head, tail, cross)
        if self.node_gate is not None:
            head.x = self.node_gate(head, previous_h)
            tail.x = self.node_gate(tail, previous_t)
            readout_h, readout_t = molecular_readout(head), molecular_readout(tail)
        if self.history_readout is not None:
            readout_h, readout_t = self.history_readout(head), self.history_readout(tail)
        return head, tail, readout_h, readout_t, w_h, w_t


class FastHDN(HDN_DDI):
    """Keep the original pooling and decoder, with independent encoder interventions."""

    def __init__(self, arm, **kwargs):
        super().__init__(**kwargs)
        self.with_history = arm in ('b4', 'b5')
        width = kwargs['hidd_dim']
        for depth, block in enumerate(self.blocks):
            if arm in ('b3', 'b5'):
                block.interAtt = DirectedInterGraph(width, key_dim=8)
            if arm != 'b3':
                block = FastBlock(block, depth, width, arm)
                self.blocks[depth] = block
                setattr(self, f'block{depth}', block)

    def _encode_input(self, graph):
        super()._encode_input(graph)
        if self.with_history:
            graph.brics_mask = graph.y == 1
            graph.brics_owner = graph.batch[graph.brics_mask]
            graph.brics_history = []


def model_for(arm, protocol='full'):
    if arm == 'baseline':
        model = HDN_DDI(**MODEL_ARGS)
    else:
        variant = FastHDN if protocol == 'fast' else RaceHDN
        model = variant(arm, **MODEL_ARGS)
    model = model.cuda()
    for block in model.blocks:
        if block.interAtt.inter.add_self_loops or block.intraAtt.intra.add_self_loops or block.pool.add_self_loops:
            raise ValueError('Unexpected attention self-loop configuration')
    return model


def joint_classify(model, head, tail, cross):
    """Run the local operators on the disjoint union; keep directed message order."""
    num_head = head.num_nodes
    num_pairs = head.graph_count
    joint = Data(x=torch.cat((head.x, tail.x)),
                 y=torch.cat((head.y, tail.y)),
                 edge_index=torch.cat((head.edge_index, tail.edge_index + num_head), dim=1),
                 batch=torch.cat((head.batch, tail.batch + num_pairs)),
                 molecular_nodes=torch.cat((head.molecular_nodes, tail.molecular_nodes + num_head)),
                 graph_count=2 * num_pairs, self_loops_included=True)
    model._encode_input(joint)
    sequence = []
    for block in model.blocks:
        wrapped = isinstance(block, FastBlock)
        original = block.message_passing if wrapped else block
        previous = joint.x
        h, t = previous[:num_head], previous[num_head:]
        intra = original.intraAtt(joint)
        to_head, to_tail = original.interAtt(SimpleNamespace(x=h), SimpleNamespace(x=t), cross)
        message = torch.cat((intra, torch.cat((to_head, to_tail))), dim=1)
        pooled_input = F.elu(normalize_graph(original.norm, joint, message))
        joint.x = original.pool(pooled_input, joint.edge_index)
        if wrapped and block.node_gate is not None:
            joint.x = block.node_gate(joint, previous)
        readout = (block.history_readout(joint) if wrapped and block.history_readout is not None
                   else molecular_readout(joint))
        sequence.append(readout)
    stacked = torch.stack(sequence, dim=1)
    h, t = stacked[:num_pairs], stacked[num_pairs:]
    return model.KGE.score_all(h, t, model.co_attention(h, t))


def parameter_record(model):
    total = sum(p.numel() for p in model.parameters())
    return dict(parameters=total, baseline_parameters=BASELINE_PARAMS,
                parameter_delta=total - BASELINE_PARAMS, parameter_delta_fraction=total / BASELINE_PARAMS - 1,
                decoder_parameters=sum(p.numel() for module in (model.KGE, model.co_attention) for p in module.parameters()))


def make_optimizer(model, budget, fast):
    options = {'fused': True} if fast else {}
    return torch.optim.Adam(model.parameters(), lr=budget['lr'],
                            weight_decay=budget['weight_decay'], **options)


def locked_split(rows, split_fn, seed):
    path = frozen_split(seed)
    config = read(path.parents[1] / 'config.json')
    fields = ('epochs', 'patience', 'batch_size', 'evaluation_batch_size', 'lr', 'weight_decay')
    if any(config[key] != BUDGET[key] for key in fields) or config['training_loss'] != BUDGET['loss']:
        raise ValueError('The race budget differs from the frozen CE config')
    if sha(SA_DDI / 'dataset.py') != config['split_source_sha256']:
        raise ValueError('The split source differs from archive')
    if Path(config['graphs']).resolve() != GRAPH_CACHE or len(rows) != config['usable_rows']:
        raise ValueError('DrugBank or graph cache differs from archive')
    splits, source = split_fn(rows, seed)
    audit = audit_split(splits, source)
    archived_bytes = path.read_bytes()
    rendered = json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if b'\r\n' in archived_bytes:
        rendered = rendered.replace('\n', '\r\n')
    split_hash = hashlib.sha256(rendered.encode('utf-8')).hexdigest()
    if split_hash != sha(path):
        raise ValueError(f'Frozen split hash mismatch for seed {seed}')
    return splits, audit, path, rendered.encode('utf-8'), split_hash


def require_finite(tensor, context):
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(context)


def score_payload(rows, y, logits, probabilities):
    np.testing.assert_array_equal(y, rows.Y.to_numpy())
    expected = (len(y), len(CLASSES))
    if logits.shape != expected or probabilities.shape != expected:
        raise ValueError(f'Invalid score shape, expected {expected}')
    if not np.isfinite(logits).all() or not np.isfinite(probabilities).all():
        raise FloatingPointError('Non-finite logits or probabilities')
    np.testing.assert_allclose(probabilities.sum(1), 1., rtol=0, atol=1e-6)
    return dict(row=rows.index.to_numpy(), y=y, logits=logits, p=probabilities)


def smoke_all(rows, collate, split_fn, seed, protocol='full'):
    from io import BytesIO

    (train, _, _), _, _, _, digest = locked_split(rows, split_fn, seed)
    sample = train.sample(n=32, random_state=seed)
    set_seed(seed)
    baseline = HDN_DDI(**MODEL_ARGS)
    if sum(p.numel() for p in baseline.parameters()) != BASELINE_PARAMS:
        raise ValueError('Unexpected parameter count for original HDN')
    baseline_state = baseline.state_dict()
    fast = protocol == 'fast'
    for arm in FAST_ARMS if fast else ARMS:
        set_seed(seed)
        model = model_for(arm, protocol).train()
        param = parameter_record(model)
        if arm == 'b5' and param['parameter_delta_fraction'] > (.06 if fast else .05):
            raise ValueError('B5 total parameter growth exceeds its design budget')
        for key, parameter in model.state_dict().items():
            if key.startswith(('KGE.', 'co_attention.')):
                torch.testing.assert_close(parameter.cpu(), baseline_state[key], rtol=0, atol=0)
        h, t, cross, y = next(iter(make_loader(sample, collate, len(sample))))
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=fast):
            classify = joint_classify if fast else lambda model, h, t, cross: model.classify(h, t, cross)
            logits = classify(model, h.cuda(), t.cuda(), cross.cuda())
            objective = F.cross_entropy(logits, y.cuda())
        if logits.dtype != (torch.bfloat16 if fast else torch.float32) or objective.dtype != torch.float32:
            raise ValueError(f'{arm} unexpected autocast dtype')
        require_finite(objective, f'{arm} loss')
        objective.backward()
        gradients = [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]
        missing = [name for name, p in model.named_parameters() if p.grad is None and '.readout.' not in name]
        if missing:
            raise ValueError(f'{arm} missing gradients for {missing}')
        for name, grad in gradients:
            require_finite(grad, f'{arm} gradient of {name}')
        if model.KGE.rel_emb.weight.grad.norm().item() == 0:
            raise ValueError(f'{arm} has a zero RESCAL gradient')
        if fast:
            make_optimizer(model, FAST_BUDGET, fast=True).step()
            for name, parameter in model.named_parameters():
                require_finite(parameter, f'{arm} parameter {name} after AMP optimizer step')
        del logits
        h, t, cross, y = next(iter(make_loader(sample, collate, len(sample))))
        with torch.inference_mode():
            model.eval()
            h, t, cross = h.cuda(), t.cuda(), cross.cuda()
            if fast:
                joint_logits = joint_classify(model, h, t, cross)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    split_amp = model.classify(h.clone(), t.clone(), cross)
                    joint_amp = joint_classify(model, h, t, cross)
                torch.testing.assert_close(joint_amp.float(), split_amp.float(), atol=.02, rtol=.04)
            logits = model.classify(h, t, cross)
            if fast:
                torch.testing.assert_close(joint_logits, logits, atol=3e-5, rtol=3e-5)
        if logits.dtype != torch.float32:
            raise ValueError(f'{arm} evaluation must produce float32 logits')
        payload = score_payload(sample, y.numpy(), logits.cpu().numpy(), logits.softmax(1).cpu().numpy())
        with BytesIO() as handle:
            np.savez_compressed(handle, **payload)
            handle.seek(0)
            with np.load(handle, allow_pickle=False) as scores:
                for key, value in payload.items():
                    np.testing.assert_array_equal(scores[key], value)
        positions = geometry(model.eval(), collate, sample, BUDGET['evaluation_batch_size'], seed)
        if len(positions) != 7 or any(not math.isfinite(row['effective_rank']) for row in positions):
            raise ValueError(f'{arm} invalid geometry')
        for row in positions[1:]:
            entropy = row['inter_entropy_normalized']
            if entropy is None or not 0. <= entropy <= 1.00001:
                raise ValueError(f'{arm} invalid cross-attention entropy')
        output = (FAST_OUTPUT if fast else OUTPUT) / arm / f'seed-{seed}'
        output.mkdir(parents=True, exist_ok=True)
        record = dict(arm=arm, seed=seed, protocol=protocol, split_sha256=digest, **param, shapes={
            key: list(value.shape) for key, value in payload.items()}, loss=objective.item(),
            train_dtype='bfloat16' if fast else 'float32', eval_dtype='float32',
            finite_gradients=len(gradients), geometry_positions=len(positions), passed=True)
        if not (output / 'smoke.json').exists():
            write(output / 'smoke.json', record)
        say(json.dumps(record, allow_nan=False))


class IndexedRows:
    def __init__(self, rows, collate):
        self.rows = rows
        self.collate = collate
        self.head = rows.ID1.map(collate.drug_indices).to_numpy(dtype=np.int64)
        self.tail = rows.ID2.map(collate.drug_indices).to_numpy(dtype=np.int64)
        self.y = rows.Y.to_numpy(dtype=np.int64)

    def batch(self, index):
        index = index.numpy()
        graphs = self.collate.indexed(self.head[index], self.tail[index])
        return (*[g.pin_memory() for g in graphs], torch.from_numpy(self.y[index]).pin_memory())

    def loader(self, batch_size, generator=None):
        # The baseline's DataLoader consumes the generator the same way for its base seed
        # and RandomSampler. The dataset only changes from row tuples to row offsets.
        return DataLoader(range(len(self.rows)), batch_size=batch_size,
                          shuffle=generator is not None, generator=generator)


def prefetch(data, loader, executor):
    from collections import deque
    from itertools import islice

    offsets = iter(loader)
    pending = deque(executor.submit(data.batch, idx) for idx in islice(offsets, 4))
    while pending:
        ready = pending.popleft()
        index = next(offsets, None)
        if index is not None:
            pending.append(executor.submit(data.batch, index))
        yield ready.result()


def run_batches(model, data, loader, executor, optimizer=None, save_logits=False, fast=False):
    training = optimizer is not None
    model.train(training)
    batches, logits_out, probabilities_out, labels = 0, [], [], []
    total_loss = torch.zeros((), device='cuda', dtype=torch.float64)
    with torch.enable_grad() if training else torch.inference_mode():
        for h, t, cross, target in prefetch(data, loader, executor):
            if training:
                optimizer.zero_grad(set_to_none=True)
            h, t, cross, target_cuda = (value.cuda(non_blocking=True) for value in (h, t, cross, target))
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=training and fast):
                logits = joint_classify(model, h, t, cross) if training and fast else model.classify(h, t, cross)
                loss = F.cross_entropy(logits, target_cuda)
            if training:
                loss.backward()
                optimizer.step()
            else:
                probabilities_out.append(logits.softmax(dim=1))
                labels.append(target.numpy())
                if save_logits:
                    logits_out.append(logits)
            total_loss.add_(loss.detach(), alpha=len(target))
            batches += 1
    loss = total_loss.item() / len(data.rows)
    if not math.isfinite(loss):
        raise FloatingPointError('Non-finite epoch loss')
    if training:
        return loss, batches
    y = np.concatenate(labels)
    np.testing.assert_array_equal(y, data.y)
    p = torch.cat(probabilities_out).cpu().numpy()
    logits = torch.cat(logits_out).cpu().numpy() if save_logits else None
    if not np.isfinite(p).all():
        raise FloatingPointError('Non-finite evaluation probabilities')
    return loss, p, y, logits


def atomic_checkpoint(path, payload):
    pending = path.with_suffix('.tmp')
    torch.save(payload, pending)
    pending.replace(path)


def history_line(handle, record):
    print(json.dumps(record, allow_nan=False), file=handle, flush=True)


@torch.inference_mode()
def check_fast_precision(model, warm):
    model.eval()
    offsets = torch.arange(min(FAST_BUDGET['evaluation_batch_size'], len(warm.rows)))
    h, t, cross, y = warm.batch(offsets)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        amp_raw = joint_classify(model, h.cuda(), t.cuda(), cross.cuda())
    exact = model.classify(h.cuda(), t.cuda(), cross.cuda())
    if amp_raw.dtype != torch.bfloat16 or exact.dtype != torch.float32:
        raise ValueError('Unexpected inference precision during fast preflight')
    amp = amp_raw.float()
    require_finite(amp, 'BF16 warm-val precision preflight')
    require_finite(exact, 'FP32 warm-val precision preflight')
    labels = y.cuda()
    return dict(rows=len(y), fp32_ce=F.cross_entropy(exact, labels).item(),
                bf16_ce=F.cross_entropy(amp, labels).item(),
                top1_agreement=(amp.argmax(1) == exact.argmax(1)).float().mean().item(),
                mean_absolute_logit_delta=(amp - exact).abs().mean().item(),
                max_absolute_logit_delta=(amp - exact).abs().max().item())


def validation_due(epoch, fast):
    return not fast or epoch > 12 or epoch % 2 == 0


def train_model(arm, seed, model, train, warm, out, compute, resume, protocol):
    start = perf_counter()
    fast = protocol == 'fast'
    budget = FAST_BUDGET if fast else BUDGET
    generator = torch.Generator().manual_seed(seed)
    train_loader = train.loader(budget['batch_size'], generator)
    val_loader = warm.loader(budget['evaluation_batch_size'])
    optimizer = make_optimizer(model, budget, fast)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=budget['lr_gamma'])
    best, best_val, stop_epoch = None, None, None
    initial_epoch = 1
    history_path = out / 'history.jsonl'
    last_path = out / 'last.pt'
    if resume and last_path.exists():
        # last.pt is written by this run and contains only tensors and built-in containers.
        last = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(last['state_dict'])
        optimizer.load_state_dict(last['optimizer'])
        scheduler.load_state_dict(last['scheduler'])
        generator.set_state(last['sampler_rng'])
        torch.set_rng_state(last['cpu_rng'])
        torch.cuda.set_rng_state(last['cuda_rng'])
        best, best_val, stop_epoch = last['best'], last['best_validation'], last['patience_trigger_epoch']
        initial_epoch = last['record']['epoch'] + 1
        if best is not None:
            atomic_checkpoint(out / 'best.pt', best)
        prior = [json.loads(line) for line in history_path.read_text(encoding='utf-8').splitlines()] if history_path.exists() else []
        observed = [r['epoch'] for r in prior]
        if observed == list(range(1, initial_epoch - 1)):
            with history_path.open('a', encoding='utf-8') as handle:
                history_line(handle, last['record'])
        elif observed != list(range(1, initial_epoch)):
            raise ValueError('Epoch journal differs from last.pt')
    elif history_path.exists():
        raise ValueError('Epoch history exists without a resumable checkpoint')

    epoch_limit = stop_epoch if fast and stop_epoch is not None else budget['epochs']
    with ThreadPoolExecutor(max_workers=2) as executor, history_path.open('a', encoding='utf-8') as history:
        for epoch in range(initial_epoch, epoch_limit + 1):
            tick = perf_counter()
            learning_rate = scheduler.get_last_lr()[0]
            train_loss, batches = run_batches(model, train, train_loader, executor, optimizer, fast=fast)
            train_seconds = perf_counter() - tick
            preflight = check_fast_precision(model, warm) if fast and epoch == 1 else None
            if fast:
                norms = torch._foreach_norm([p.detach() for p in model.parameters()])
                require_finite(torch.stack(norms), f'{arm} parameters after epoch {epoch}')
            validation = None
            eligible = False
            is_best = False
            if validation_due(epoch, fast):
                val_loss, p, y, _ = run_batches(model, warm, val_loader, executor)
                validation = dict(loss=val_loss, **compute(p, y))
                eligible = stop_epoch is None
                is_best = eligible and (best_val is None or
                                        (validation['F1'], -val_loss) > (best_val['F1'], -best_val['loss']))
                if is_best:
                    best_val = validation
                    best = dict(arm=arm, protocol=protocol, model_args=MODEL_ARGS, epoch=epoch,
                                class_ids=list(range(1, 87)),
                                state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()})
                    atomic_checkpoint(out / 'best.pt', best)
                if eligible and epoch - best['epoch'] >= budget['patience']:
                    stop_epoch = epoch
            # Keep auditing the 50-epoch budget after a patience event. Only the prefix
            # of epochs permitted by the archived rule can influence best.pt.
            scheduler.step()
            record = dict(epoch=epoch, train_loss=train_loss, train_batches=batches, lr=learning_rate,
                          train_seconds=train_seconds, seconds=perf_counter() - tick, validation=validation,
                          checkpoint_eligible=eligible, is_best=is_best, patience_trigger_epoch=stop_epoch)
            if preflight is not None:
                record['precision_preflight'] = preflight
            atomic_checkpoint(last_path, dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                                              scheduler=scheduler.state_dict(), best=best, best_validation=best_val,
                                              patience_trigger_epoch=stop_epoch, record=record,
                                              cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                                              sampler_rng=generator.get_state()))
            history_line(history, record)
            say(f'{arm} seed {seed} {epoch}/{budget["epochs"]} ' + json.dumps(record, allow_nan=False))
            if fast and stop_epoch is not None:
                break
    journal = [json.loads(line) for line in history_path.read_text(encoding='utf-8').splitlines()]
    expected = stop_epoch if fast and stop_epoch is not None else budget['epochs']
    if [r['epoch'] for r in journal] != list(range(1, expected + 1)):
        raise ValueError('Training journal must reach the protocol budget or early-stop epoch')
    selected = max((r for r in journal if r['checkpoint_eligible']),
                   key=lambda r: (r['validation']['F1'], -r['validation']['loss']))
    if best['epoch'] != selected['epoch'] or best_val != selected['validation']:
        raise ValueError('Best epoch does not match the warm-val selection rule')
    checkpoint = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['epoch'] != best['epoch']:
        raise ValueError('Best checkpoint and training journal disagree')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return best['epoch'], best_val, stop_epoch, journal, perf_counter() - start


def slice_score(probabilities, labels, frame, classes):
    slices = row_groups(frame)
    result = {}
    for group, mask in slices.items():
        p, y = probabilities[mask], labels[mask]
        support, f1, recall = distribution_metrics(y, p.argmax(1))
        present = support > 0
        ap = np.zeros(len(CLASSES))
        if present.any():
            ap[present] = average_precision_score(y[:, None] == CLASSES[present], p[:, present], average=None)
        selections = {group: present}
        if group == 'All':
            selections.update({key: active & present for key, active in classes.items()})
        for name, events in selections.items():
            result[name] = dict(rows=int(support[events].sum()), classes=int(events.sum()),
                                F1=float(f1[events].mean()) if events.any() else None,
                                AUPR=float(ap[events].mean()) if events.any() else None,
                                macro_recall=float(recall[events].mean()) if events.any() else None)
    return result


def compare_slices(train, test, probabilities, baseline_dir, seed, compute, reference_metrics=None, fast=False):
    archive = baseline_dir / 'test-scores.npz'
    with np.load(archive, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['row'], test.index)
        np.testing.assert_array_equal(saved['y'], test.Y)
        baseline = saved['p']
    y = test.Y.to_numpy()
    archived = reference_metrics if reference_metrics is not None else read(baseline_dir / 'metrics.json')['test']
    replay = compute(baseline, y)
    np.testing.assert_allclose([replay['F1'], replay['AUPR']], [archived['F1'], archived['AUPR']], atol=1e-10, rtol=0)
    fingerprints, sizes = chemistry(drug_ids(train) | drug_ids(test))
    frame, _ = group_test_drugs(train, test, fingerprints, sizes)
    groups = class_groups(train)
    base = slice_score(baseline, y, frame, groups)
    actual = slice_score(probabilities, y, frame, groups)
    np.testing.assert_allclose([base['All']['F1'], base['All']['AUPR']], [archived['F1'], archived['AUPR']],
                               atol=1e-10, rtol=0)
    reference = 'baseline_fast' if fast else 'archived HDN'
    return dict(seed=seed, reference=reference, archived_metrics=archived, archived_scores=str(archive),
                archived_scores_sha256=sha(archive), comparison=f'same rows, per-seed, arm minus {reference}',
                definitions=dict(class_groups='outer train class-count quartiles; keep all rows for FP and AP',
                                 drug_groups='Morgan Tanimoto >= .60 G1, >= .40 G2, otherwise G3',
                                 averaging='over classes with positive true support in the evaluation slice'),
                event_classes={key: (CLASSES[mask] + 1).tolist() for key, mask in groups.items()},
                slices={name: dict(arm=point, baseline=base[name],
                        delta={key: point[key] - base[name][key] if point[key] is not None else None
                               for key in SUMMARY_NAMES}) for name, point in actual.items()})


def compare_geometry(model, collate, test, seed, fast_reference=None):
    candidate = geometry(model, collate, test, BUDGET['evaluation_batch_size'], seed)
    probe_file = OUTPUT.parent / 'probes' / f'seed-{seed}.json'
    if fast_reference is not None:
        baseline = [entry['arm'] for entry in read(fast_reference)['positions']]
        origin = str(fast_reference)
    elif probe_file.exists():
        baseline = read(probe_file)['B1-a']
        origin = str(probe_file)
    else:
        checkpoint = torch.load(frozen_split(seed).with_name('best.pt'), map_location='cpu', weights_only=True)
        original = HDN_DDI(**checkpoint['model_args']).cuda().eval()
        original.load_state_dict(checkpoint['state_dict'])
        baseline = geometry(original, collate, test, BUDGET['evaluation_batch_size'], seed)
        origin = str(frozen_split(seed).with_name('best.pt'))
    keys = ('raw_cosine', 'centered_cosine', 'effective_rank', 'mad', 'inter_entropy_normalized')
    checks = []
    for arm, reference in zip(candidate, baseline, strict=True):
        for key in ('position', 'sample_row_sha256', 'sampled_rows', 'nodes', 'pairs', 'attention_receiver_heads'):
            if arm[key] != reference[key]:
                raise ValueError(f'Geometry sample or attention layout differs for {key}')
        checks.append(dict(position=arm['position'], arm=arm, baseline=reference,
                           delta={key: arm[key] - reference[key] if arm[key] is not None else None for key in keys}))
    return dict(seed=seed, archive=origin, sample_row_sha256=candidate[0]['sample_row_sha256'],
                sampled_rows=candidate[0]['sampled_rows'], geometry_definition='run_v2_existence_probes.geometry',
                positions=checks)


def write_scores(out, split, rows, result):
    loss, p, y, logits = result
    payload = score_payload(rows, y, logits, p)
    path = out / f'{split}-scores.npz'
    if not path.exists():
        pending = out / f'{split}-scores.pending.npz'
        np.savez_compressed(pending, **payload)
        pending.replace(path)
    else:
        # A resume after a partial export must preserve the saved checkpoint's row order.
        with np.load(path, allow_pickle=False) as saved:
            for key in ('row', 'y'):
                np.testing.assert_array_equal(saved[key], payload[key])
            for key in ('logits', 'p'):
                np.testing.assert_allclose(saved[key], payload[key], atol=3e-4, rtol=1e-5)
            p = saved['p']
    return loss, p, y


def make_summary(out, metrics, slices, geo, parameters, history):
    trial, anchor = slices['slices']['All']['arm'], slices['slices']['All']['baseline']
    lines = [f'# {metrics["arm"].upper()} · seed {metrics["seed"]}', '',
             f"Warm-val 选择 epoch {metrics['best_epoch']}，完成 {metrics['actual_epochs']} 轮。"
             f" 每轮耗时中位数 {np.median([r['seconds'] for r in history]):.1f} 秒。",
             f"模型参数 {parameters['parameters']:,}，HDN 为 {BASELINE_PARAMS:,}，"
             f"变化 {parameters['parameter_delta_fraction']:+.2%}。", '',
             f"测试 Macro-F1 **{trial['F1']:.2%}**，Macro-AP **{trial['AUPR']:.2%}**。"
             f" 同种子 {slices['reference']} 为 **{anchor['F1']:.2%} / {anchor['AUPR']:.2%}**。", '',
             '| 切片 | 记录数 | Macro-F1 % | Macro-AP % | Macro-Recall % | ΔF1 pp | ΔAP pp | ΔRecall pp |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in ('All', 'Head', 'Middle', 'Tail', 'G1', 'G2', 'G3', 'Head-cold', 'Tail-cold'):
        record = slices['slices'][name]
        point, delta = record['arm'], record['delta']
        values = [f'{100 * point[key]:.2f}' if point[key] is not None else '—' for key in SUMMARY_NAMES]
        changes = [f'{100 * delta[key]:+.2f}' if delta[key] is not None else '—' for key in SUMMARY_NAMES]
        lines.append('| ' + ' | '.join([name, str(point['rows']), *values, *changes]) + ' |')
    lines.extend(['', '## 相同 2,000 对的 BRICS 几何', '',
                  '| 位置 | 对照有效秩 | 候选有效秩 | 对照归一化熵 | 候选归一化熵 | 候选 centered cosine | 候选 MAD |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for r in geo['positions']:
        now, base = r['arm'], r['baseline']
        values = [base['effective_rank'], now['effective_rank'], base['inter_entropy_normalized'],
                  now['inter_entropy_normalized'], now['centered_cosine'], now['mad']]
        lines.append('| ' + ' | '.join([r['position'], *[f'{x:.4f}' if x is not None else '—' for x in values]]) + ' |')
    if metrics['patience_trigger_epoch'] is not None and metrics['protocol'] == 'fast':
        lines.extend(['', f"Patience 于 epoch {metrics['patience_trigger_epoch']} 触发，立即结束训练。"])
    elif metrics['patience_trigger_epoch'] is not None:
        lines.extend(['', f"Patience 于 epoch {metrics['patience_trigger_epoch']} 触发。随后继续记录训练和验证，"
                      '后续 epoch 的权重无选模资格。'])
    end = geo['positions'][-1]
    all_delta = slices['slices']['All']['delta']
    lines.extend(['', '## 诊断', '',
                  f"Block 5 有效秩变化 {end['delta']['effective_rank']:+.2f}。"
                  f"归一化交互熵变化 {end['delta']['inter_entropy_normalized']:+.4f}。"
                  f"同种子测试 Macro-F1 / Macro-AP 变化 {100 * all_delta['F1']:+.2f} / "
                  f"{100 * all_delta['AUPR']:+.2f} pp。"])
    with (out / 'summary.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def run(arm, seed, rows, collate, split_fn, compute, resume, protocol='full'):
    split, audit, archive, split_bytes, digest = locked_split(rows, split_fn, seed)
    train, warm, test = split
    fast = protocol == 'fast'
    root = FAST_OUTPUT if fast else OUTPUT
    budget = FAST_BUDGET if fast else BUDGET
    out = root / arm / f'seed-{seed}'
    reference = root / 'baseline' / f'seed-{seed}' if fast else archive.parent
    if fast and arm != 'baseline':
        anchor = read(reference / 'config.json')
        if anchor['split_sha256'] != digest or any(anchor[key] != value for key, value in budget.items()):
            raise ValueError('Fast baseline and candidate must share the split and budget')
        if not (reference / 'metrics.json').is_file():
            raise ValueError('Complete baseline_fast before training a fast candidate')
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'config.json'
    if config_path.exists() != resume:
        raise ValueError('Use --resume for an existing formal run, or omit it for a fresh run')
    if (out / 'metrics.json').exists():
        raise ValueError(f'Formal run already completed at {out}')
    set_seed(seed)
    model = model_for(arm, protocol)
    config = dict(arm=arm, seed=seed, protocol=protocol, **budget, model_args=MODEL_ARGS,
                  architecture=(FAST_DETAILS if fast else DETAILS)[arm], inspiration=PAPERS.get(arm, PAPERS),
                  **parameter_record(model), split_sha256=digest, archived_split=str(archive),
                  row_index_sha256=audit['row_index_sha256'], split_sizes=audit['split_sizes'],
                  graph_blob=GRAPH_BLOB, data_source_sha256=sha(SA_DDI / 'dataset.py'),
                  implementation_sha256={path.name: sha(path) for path in [
                      Path(__file__), *[Path(__file__).with_name(name) for name in
                                       ('models.py', 'layers.py', 'train_ddi86.py', 'pair_batch.py',
                                        'run_v2_existence_probes.py')]]},
                  optimizer='torch.optim.Adam(fused=True)' if fast else 'torch.optim.Adam',
                  scheduler='ExponentialLR', device=torch.cuda.get_device_name(),
                  python=sys.executable, torch=torch.__version__, pyg=torch_geometric.__version__,
                  cuda=torch.version.cuda, dtype='float32', train_autocast='bfloat16' if fast else None, tf32=False,
                  train_local_ops='disjoint graph union' if fast else 'separate graphs',
                  validation_epochs=[e for e in range(1, budget['epochs'] + 1) if validation_due(e, fast)],
                  sampling='archived seeded PyTorch DataLoader with indexed collation and bounded pinned prefetch',
                  checkpoint_rule='warm-val Macro-F1, then smaller CE; patience measured in elapsed epochs',
                  patience_action='stop immediately' if fast else 'freeze eligibility and finish audit budget')
    if resume:
        if config != read(config_path) or sha(out / 'split.json') != digest:
            raise ValueError('Resume provenance differs from the saved run')
    else:
        with (out / 'split.json').open('xb') as handle:
            handle.write(split_bytes)
        write(config_path, config)
    say(f'{arm} seed {seed}, split SHA256 {digest}, {config["parameters"]:,} parameters, {out}')
    training_data, validation_data = IndexedRows(train, collate), IndexedRows(warm, collate)
    best, val, stopped, journal, elapsed = train_model(
        arm, seed, model, training_data, validation_data, out, compute, resume, protocol)
    say(f'{arm} seed {seed}, selected epoch {best}. Running frozen export and geometry.')
    test_data = IndexedRows(test, collate)
    with ThreadPoolExecutor(max_workers=2) as executor:
        validation = run_batches(model, validation_data, validation_data.loader(budget['evaluation_batch_size']),
                                 executor, save_logits=True)
        final = run_batches(model, test_data, test_data.loader(budget['evaluation_batch_size']),
                            executor, save_logits=True)
    _, vp, vy = write_scores(out, 'validation', warm, validation)
    test_loss, p, y = write_scores(out, 'test', test, final)
    np.testing.assert_allclose(compute(vp, vy)['F1'], val['F1'], atol=1e-4, rtol=0)
    metrics = dict(arm=arm, seed=seed, protocol=protocol, best_epoch=best, validation=val,
                   test=dict(loss=test_loss, **compute(p, y)),
                   actual_epochs=len(journal), patience_trigger_epoch=stopped,
                   evaluated_rows={'validation': len(vy), 'test': len(y)},
                   train_compute_seconds=sum(record['seconds'] for record in journal),
                   this_invocation_training_seconds=elapsed)
    own_anchor = metrics['test'] if fast and arm == 'baseline' else None
    per_slice = compare_slices(train, test, p, reference, seed, compute, own_anchor, fast)
    fast_geometry = reference / 'geometry-check.json' if fast and arm != 'baseline' else None
    geo = compare_geometry(model.eval(), collate, test, seed, fast_geometry)
    for name, payload in [('slice-metrics.json', per_slice), ('geometry-check.json', geo)]:
        if not (out / name).exists():
            write(out / name, payload)
    if not (out / 'summary.md').exists():
        make_summary(out, metrics, per_slice, geo, config, journal)
    write(out / 'metrics.json', metrics)
    say(f'{arm} seed {seed} complete: ' + json.dumps(metrics, allow_nan=False))


def write_leaderboard(seed):
    folders = {arm: FAST_OUTPUT / arm / f'seed-{seed}' for arm in FAST_ARMS}
    if any(not (folder / 'metrics.json').exists() for folder in folders.values()):
        return
    rules = 'seed-42 初赛以相对同协议 baseline_fast 的全量 Macro-F1 和 Macro-AP 同时严格提升为晋级条件。'
    entries = {}
    for arm, folder in folders.items():
        config = read(folder / 'config.json')
        metrics = read(folder / 'metrics.json')
        per_slice = read(folder / 'slice-metrics.json')
        geometry_result = read(folder / 'geometry-check.json')
        if config['protocol'] != 'fast' or metrics['protocol'] != 'fast' or per_slice['reference'] != 'baseline_fast':
            raise ValueError(f'{arm} does not use the fast protocol and anchor')
        journal = [json.loads(line) for line in (folder / 'history.jsonl').read_text(encoding='utf-8').splitlines()]
        delta = per_slice['slices']['All']['delta']
        decision = '对照' if arm == 'baseline' else ('晋级' if delta['F1'] > 0 and delta['AUPR'] > 0 else '淘汰')
        entries[arm] = dict(arm=arm, decision=decision, config=config, metrics=metrics,
                            slices=per_slice['slices'], score_reference_sha256=per_slice['archived_scores_sha256'],
                            geometry={r['position']: r['arm'] for r in geometry_result['positions']},
                            median_epoch_seconds=float(np.median([r['seconds'] for r in journal])),
                            first_epoch=journal[0])
    anchor = entries['baseline']
    for entry in entries.values():
        if (anchor['config']['split_sha256'] != entry['config']['split_sha256']
                or anchor['score_reference_sha256'] != entry['score_reference_sha256']):
            raise ValueError('Inconsistent score reference or frozen split in leaderboard')
        for key in FAST_BUDGET:
            if entry['config'][key] != anchor['config'][key]:
                raise ValueError(f'Inconsistent fast budget for {key}')
        entry['geometry_vs_baseline_fast'] = {}
        for position, row in entry['geometry'].items():
            original = anchor['geometry'][position]
            if row['sample_row_sha256'] != original['sample_row_sha256']:
                raise ValueError('Leaderboard geometry inputs differ')
            entry['geometry_vs_baseline_fast'][position] = {
                key: row[key] - original[key] if row[key] is not None else None
                for key in ('effective_rank', 'inter_entropy_normalized')}

    lines = ['# 阶段 4A · 问题 B 加速初赛（seed 42）', '', rules,
             '验证和所有落盘分数使用 float32。所有差值为同一测试记录上的配对差值。',
             '', '| Arm | 决定 | 参数 | Best epoch | 实际轮数 | 每轮耗时中位秒数 | F1 % | AP % | ΔF1 pp | ΔAP pp |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    ordered = sorted(entries.values(), key=lambda e: -e['metrics']['test']['F1'])
    for entry in ordered:
        m, point = entry['metrics'], entry['slices']['All']
        lines.append(f"| {entry['arm']} | {entry['decision']} | {entry['config']['parameters']:,} | {m['best_epoch']} | "
                     f"{m['actual_epochs']} | {entry['median_epoch_seconds']:.1f} | {100 * point['arm']['F1']:.2f} | "
                     f"{100 * point['arm']['AUPR']:.2f} | {100 * point['delta']['F1']:+.2f} | "
                     f"{100 * point['delta']['AUPR']:+.2f} |")
    lines.extend(['', '## 同切片配对对照', '',
                  '| Arm | 切片 | F1 % | AP % | Recall % | ΔF1 pp | ΔAP pp | ΔRecall pp |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for entry in ordered:
        for group in ('All', 'Head', 'Middle', 'Tail', 'G1', 'G2', 'G3', 'Head-cold', 'Tail-cold'):
            row = entry['slices'][group]
            letters = [f'{100 * row["arm"][key]:.2f}' for key in SUMMARY_NAMES]
            letters.extend(f'{100 * row["delta"][key]:+.2f}' for key in SUMMARY_NAMES)
            lines.append('| ' + ' | '.join([entry['arm'], group, *letters]) + ' |')
    lines.extend(['', '## 匹配的 2,000 对 BRICS 几何', '',
                  '| Arm | 位置 | 有效秩 | Δ有效秩 | 归一化交互熵 | Δ熵 |',
                  '| --- | --- | ---: | ---: | ---: | ---: |'])
    for entry in ordered:
        for level in range(6):
            key = f'Block {level}'
            g, delta = entry['geometry'][key], entry['geometry_vs_baseline_fast'][key]
            lines.append(f"| {entry['arm']} | {key} | {g['effective_rank']:.2f} | {delta['effective_rank']:+.2f} | "
                         f"{g['inter_entropy_normalized']:.4f} | {delta['inter_entropy_normalized']:+.4f} |")
    report = dict(seed=seed, reference='baseline_fast', advancement_rule=rules,
                  order_by_test_f1=[entry['arm'] for entry in ordered], arms=entries)
    json_path, markdown_path = FAST_OUTPUT / 'leaderboard.json', FAST_OUTPUT / 'leaderboard.md'
    if not json_path.exists():
        write(json_path, report)
    if not markdown_path.exists():
        with markdown_path.open('x', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')
    say(f'Fast race leaderboard complete: {markdown_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--arm', choices=('baseline', *ARMS))
    mode.add_argument('--smoke-all', action='store_true')
    mode.add_argument('--run-all', action='store_true', help='Run or resume the five fast stages in order')
    parser.add_argument('--seed', type=int, default=42, choices=SEEDS)
    parser.add_argument('--protocol', choices=('full', 'fast'), default='full')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    fast = args.protocol == 'fast'
    if args.resume and not args.arm:
        parser.error('--resume requires --arm')
    if fast and (args.seed != 42 or args.arm == 'b1'):
        parser.error('Fast screen supports baseline/b2/b3/b4/b5 on seed 42')
    if not fast and (args.run_all or args.arm == 'baseline'):
        parser.error('--run-all and baseline require --protocol fast')
    if not torch.cuda.is_available():
        parser.error('CUDA is required for the archived protocol')
    if fast and not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error('The fast protocol requires native CUDA BF16')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with threadpool_limits(limits=4):
        rows, collate, split_fn, compute = data()
        if args.smoke_all:
            smoke_all(rows, collate, split_fn, args.seed, args.protocol)
        elif args.run_all:
            for arm in FAST_ARMS:
                out = FAST_OUTPUT / arm / f'seed-{args.seed}'
                if not (out / 'metrics.json').exists():
                    run(arm, args.seed, rows, collate, split_fn, compute, (out / 'config.json').exists(), args.protocol)
            write_leaderboard(args.seed)
        else:
            run(args.arm, args.seed, rows, collate, split_fn, compute, args.resume, args.protocol)
            if fast:
                write_leaderboard(args.seed)


if __name__ == '__main__':
    main()

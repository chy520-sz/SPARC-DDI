"""Stage 5C training objectives and locked two-stage cold-drug screening."""

import argparse
import copy
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

import run_v2_stage5a_summary as stage5a
from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from run_v2_existence_probes import class_groups, data, read, sha
from run_v2_race_b import (
    BASELINE_PARAMS, FAST_BUDGET, FAST_OUTPUT, MODEL_ARGS, SUMMARY_NAMES, IndexedRows,
    atomic_checkpoint, history_line, locked_split, make_optimizer, prefetch, require_finite,
    run_batches, say, set_seed, validation_due, write_scores,
)
from run_v2_race_b_v3 import checked_anchor
from run_v2_race_c import SLICES, TrainRows, decode, joint_embeddings, restore_training
from run_v2_race_c_v2 import OUTPUT as PREVIOUS, compare_scores, show, store_npz
from train_ddi86 import HDN_DDI, SA_DDI
from train_inner_coldval_backbones import hash_index


OUTPUT = FAST_OUTPUT.with_name('race_c_v3_fast')
ARMS = ('c10', 'c11', 'c12')
SEEDS = (42, 1002, 1005)
CLASSES = 86
PROFILE_WEIGHT = .25
PROFILE_PSEUDOCOUNT = .5
PROFILE_GATE_MAX = .25
ENDPOINT_DROP = .15
EMA_START = 10
EMA_DECAY = .985
ONTOLOGY_WEIGHT = .20
EPS = 1e-10
SCREEN = dict(positive_tolerance=EPS, clear_f1_gain=.0025, max_ap_loss=.001,
              finalists=2, rank='strict dual gain first, then sum of paired F1 and AP gains')

# Applied to the primary consequence, before any resulting changes in the same template.
MECHANISMS = {
    'bioavailability': r'bioavailability',
    'absorption': r'absorption',
    'metabolism': r'metabolism',
    'excretion': r'excretion',
    'protein_binding': r'protein binding',
    'serum_concentration': r'serum concentration',
    'therapeutic_response': r'therapeutic efficacy|diagnostic agent',
    'coagulation_platelets': r'anticoagulant|antiplatelet|bleeding|thrombogenic',
    'vascular_blood_pressure': r'vasoconstrict|vasodilator|vasopressor|hypertensi|hypotensi',
    'cardiac_rhythm': r'qtc|atrioventricular|bradycard|tachycard|arrhythmogen',
    'cardiac_toxicity_failure': r'cardiotoxic|heart failure',
    'glucose': r'hypoglyc|hyperglyc',
    'fluid_electrolytes': r'calcemic|kalemi|natremi|fluid retaining|diuretic',
    'autonomic_anticholinergic': r'anticholinergic',
    'respiratory_airway': r'broncho|respiratory depressant',
    'neuromuscular_muscle': r'neuromuscular|rhabdomyolysis',
    'cns_activity': r'central nervous system|stimulatory|neuroexcitatory|sedative|antipsychotic|analgesic|serotonergic',
    'neural_sensory_toxicity': r'neurotoxic|ototoxic',
    'skin_photosensitivity': r'photosensitiz|dermatologic',
    'immune_hypersensitivity': r'immunosuppressive|hypersensitivity',
    'gastrointestinal': r'constipating|ulcerogenic',
    'organ_toxicity': r'nephrotoxic|hepatotoxic|myelosuppressive',
    'general_adverse_effects': r'adverse effects',
}


def save_json(path, result, *, identical=False):
    if identical and path.exists():
        if read(path) != result:
            raise ValueError(f'Existing experiment differs at {path}')
        return
    pending = path.with_suffix('.pending.json')
    pending.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                       encoding='utf-8')
    pending.replace(path)


def load_ontology():
    source = SA_DDI / 'data/drugbank.tab'
    templates = pd.read_csv(source, sep='\t', usecols=['Y', 'Map']).drop_duplicates().sort_values('Y')
    if templates.Y.tolist() != list(range(1, CLASSES + 1)):
        raise ValueError('Expected exactly one official template per event')
    events = []
    for event, template in templates.itertuples(index=False, name=None):
        primary = re.split(r'\b(?:resulting in|which could result)\b', template.lower(), maxsplit=1)[0]
        matches = [(match.start(), key) for key, pattern in MECHANISMS.items()
                   if (match := re.search(pattern, primary))]
        if not matches or set(re.findall(r'#drug[12]', primary)) != {'#drug1', '#drug2'}:
            raise ValueError(f'Unmapped mechanism or drug roles in event {event}: {template}')
        family = min(matches)[1]
        if re.search(r'\b(?:increas\w*|rais\w*)\b', primary):
            polarity = 'increase'
        elif re.search(r'\b(?:decreas\w*|reduc\w*|lower\w*)\b', primary):
            polarity = 'decrease'
        else:
            polarity = 'other'
        # The affected drug is #Drug2 in directed templates. Combination-level risk
        # templates without a recipient describe the pair, regardless of mention order.
        recipient = re.search(r'(?:of|to) (#drug[12])\b', primary)
        subject = f'#Drug{recipient[1][-1]}' if recipient else 'both'
        events.append(dict(event=event, label=event - 1, template=template, mechanism=family,
                           polarity=polarity, subject=subject))
    vocab = dict(mechanism=sorted({r['mechanism'] for r in events}),
                 polarity=['increase', 'decrease', 'other'], subject=['#Drug1', '#Drug2', 'both'])
    return dict(source=str(source), source_sha256=sha(source), fields_read=['Y', 'Map'],
                unique_event_count=len(events), vocab=vocab, mechanism_rules=MECHANISMS,
                subject_definition='Explicit affected drug, otherwise combination-level risk (both)',
                mechanism_definition='First mechanism term in the primary consequence, excluding downstream effects',
                events=events)


def profile_targets(train):
    packed = []
    for keys in (train.head, train.tail):
        counts = np.zeros((max(keys) + 1, CLASSES), dtype=np.int64)
        np.add.at(counts, (keys, train.y), 1)
        support = counts.sum(1)
        q = (counts + PROFILE_PSEUDOCOUNT / CLASSES) / (support[:, None] + PROFILE_PSEUDOCOUNT)
        # Map only outer-train rows into training targets. No endpoint ID enters forward.
        packed.append((torch.as_tensor(q[keys], device='cuda', dtype=torch.float32),
                       torch.as_tensor(support[keys] > 0, device='cuda')))
    return packed


class RoleHDN(HDN_DDI):
    def __init__(self):
        super().__init__(**MODEL_ARGS)
        self.head_profile_mlp = self.profile_head()
        self.tail_profile_mlp = self.profile_head()
        self.profile_gates = nn.Parameter(torch.zeros(2))

    @staticmethod
    def profile_head():
        return nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Dropout(.3), nn.Linear(32, CLASSES))

    def classify_readouts(self, head, tail):
        base = decode(self, head, tail).float()
        qh = F.log_softmax(self.head_profile_mlp(head.mean(dim=1)).float(), dim=-1)
        qt = F.log_softmax(self.tail_profile_mlp(tail.mean(dim=1)).float(), dim=-1)
        return base + self.profile_gates[0] * qh + self.profile_gates[1] * qt, (qh, qt)

    def classify(self, h, t, cross):
        head, tail, _ = self.encode(h, t, cross)
        return self.classify_readouts(head, tail)[0]


class OntologyHDN(HDN_DDI):
    def __init__(self, ontology):
        super().__init__(**MODEL_ARGS)
        vocab = ontology['vocab']
        self.ontology_hidden = nn.Sequential(nn.Linear(384, 32), nn.GELU(), nn.Dropout(.15))
        self.ontology_heads = nn.ModuleDict({name: nn.Linear(32, len(vocab[name])) for name in vocab})
        self.register_buffer('ontology_targets', torch.tensor(
            [[vocab[key].index(r[key]) for key in vocab] for r in ontology['events']], dtype=torch.long))

    def auxiliary_logits(self, head, tail):
        h, t = head.mean(dim=1), tail.mean(dim=1)
        features = self.ontology_hidden(torch.cat((h, t, h * t), dim=-1))
        return [module(features) for module in self.ontology_heads.values()]


def build_model(arm, ontology):
    if arm == 'c10':
        model = RoleHDN()
    elif arm == 'c12':
        model = OntologyHDN(ontology)
    else:
        model = HDN_DDI(**MODEL_ARGS)
    backbone = sum(p.numel() for name, p in model.named_parameters()
                   if not name.startswith(('head_profile_', 'tail_profile_', 'profile_', 'ontology_')))
    if backbone != BASELINE_PARAMS:
        raise ValueError('Original HDN parameterization changed')
    return model.cuda()


def perturb_endpoint(head, tail):
    choose_head = torch.rand((len(head), 1, 1), device=head.device) < .5
    mask = F.dropout(torch.ones_like(head[:, :1]), ENDPOINT_DROP, training=True)
    return torch.where(choose_head, head * mask, head), torch.where(choose_head, tail, tail * mask), choose_head


def training_objective(arm, model, h, t, cross, target, offsets, profiles):
    head, tail = joint_embeddings(model, h, t, cross)
    if arm == 'c11':
        head, tail, _ = perturb_endpoint(head, tail)
    if arm == 'c10':
        logits, predicted = model.classify_readouts(head, tail)
        aux = PROFILE_WEIGHT * sum(
            ((-log_q * q[offsets]).sum(1) * valid[offsets]).sum() / valid[offsets].sum().clamp_min(1)
            for log_q, (q, valid) in zip(predicted, profiles)
        )
    else:
        logits = decode(model, head, tail)
        if arm == 'c12':
            attributes = model.ontology_targets[target]
            aux = ONTOLOGY_WEIGHT * torch.stack([
                F.cross_entropy(scores.float(), attributes[:, index])
                for index, scores in enumerate(model.auxiliary_logits(head, tail))
            ]).mean()
        else:
            aux = logits.new_zeros((), dtype=torch.float32)
    ce = F.cross_entropy(logits.float(), target)
    return ce + aux, ce, aux


def training_audit(parts, tr):
    train, warm, test = parts
    known = drug_ids(train)
    cold = drug_ids(test) - known
    if (not train.index.is_unique or not train.index.intersection(warm.index).empty
            or not train.index.intersection(test.index).empty or not cold
            or cold.intersection(drug_ids(warm))
            or not (test.ID1.isin(cold) ^ test.ID2.isin(cold)).all()
            or tr.rows is not train):
        raise ValueError('Objective rows violate the frozen single-cold split')
    return dict(train_rows=len(train), train_row_sha256=hash_index(train),
                warm_row_sha256=hash_index(warm), train_drugs=len(known),
                test_cold_drugs=len(cold), training_row_overlap_with_test=0,
                training_drug_overlap_with_test_cold=0, outside_objective_sources=[])


@torch.inference_mode()
def reverse_scores(model, rows, executor):
    reverse = []
    for head, tail, cross, _ in prefetch(rows, rows.loader(FAST_BUDGET['evaluation_batch_size']), executor):
        head, tail, cross = (graph.cuda(non_blocking=True) for graph in (head, tail, cross))
        h, t, _ = model.encode(head, tail, cross)
        reverse.append(model.classify_readouts(t, h)[0] if isinstance(model, RoleHDN) else decode(model, t, h))
    result = torch.cat(reverse)
    require_finite(result, 'FP32 reverse logits')
    if result.dtype != torch.float32:
        raise ValueError('Evaluation used mixed precision')
    return result.cpu().numpy()


def smoke(parts, collate, ontology):
    train = TrainRows(parts[0], collate)
    audit = training_audit(parts, train)
    idx = np.random.default_rng(42).choice(len(train.rows), size=64, replace=False)
    h, t, graph, labels, offsets = (v.cuda() for v in train.batch(torch.as_tensor(idx)))
    profiles = profile_targets(train)
    np.testing.assert_allclose([q.sum(1).mean().item() for q, _ in profiles], [1., 1.], atol=1e-6)
    if not all(valid.all().item() for _, valid in profiles):
        raise ValueError('An observed train endpoint is masked from its own role profile')
    records = {}
    for arm in ARMS:
        set_seed(42)
        model = build_model(arm, ontology)
        info = {'parameters': sum(p.numel() for p in model.parameters())}
        info['added_parameters'] = info['parameters'] - BASELINE_PARAMS
        for amp in (False, True):
            model.train().zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                values = training_objective(arm, model, h, t, graph, labels, offsets, profiles)
            values[0].backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            require_finite(torch.stack((*values, *torch._foreach_norm(grads))), f'{arm} smoke')
            for name, p in model.named_parameters():
                if name.startswith(('head_profile', 'tail_profile', 'profile_gates', 'ontology_')):
                    if p.grad is None or not torch.count_nonzero(p.grad).item():
                        raise ValueError(f'Missing auxiliary gradient for {name}')
            info['bf16' if amp else 'fp32'] = dict(loss=values[0].item(), ce=values[1].item(),
                                                    auxiliary=values[2].item(), gradients=len(grads))
        model.eval()
        with torch.inference_mode():
            head, tail, alpha = model.encode(h.clone(), t.clone(), graph)
            original = model.KGE.score_all(head, tail, alpha)
            from_same_readouts = model.classify_readouts(head, tail)[0] if arm == 'c10' else decode(model, head, tail)
            torch.testing.assert_close(from_same_readouts, original, atol=0, rtol=0)
            normal = model.classify(h.clone(), t.clone(), graph)
            torch.testing.assert_close(normal, original, atol=5e-6, rtol=1e-5)
            require_finite(normal, f'{arm} fp32 logits')
            if normal.shape != (len(labels), CLASSES) or normal.dtype != torch.float32:
                raise ValueError('Unexpected evaluation output')
            flipped = graph.clone()
            flipped.edge_index = graph.edge_index.flip(0)
            swapped = model.classify(t.clone(), h.clone(), flipped)
            reused = model.classify_readouts(tail, head)[0] if arm == 'c10' else decode(model, tail, head)
            torch.testing.assert_close(swapped, reused, atol=5e-5, rtol=2e-5)
            if arm == 'c11':
                pert_h, pert_t, choose_head = perturb_endpoint(head, tail)
                selected = choose_head[:, 0, 0]
                if not selected.any() or selected.all():
                    raise ValueError('Endpoint simulation did not draw both roles')
                torch.testing.assert_close(pert_t[selected], tail[selected], atol=0, rtol=0)
                torch.testing.assert_close(pert_h[~selected], head[~selected], atol=0, rtol=0)
            info['initial_readout_logits_exact_original'] = True
            info['independent_forward_max_abs_error'] = (normal-original).abs().max().item()
            info['reverse_max_abs_error'] = (swapped-reused).abs().max().item()
        records[arm] = info
        say(f'{arm} smoke ' + json.dumps(info, allow_nan=False))
    return dict(arms=records, ontology_classes=ontology['unique_event_count'], split_audit=audit)


def train_epoch(arm, model, tr, loader, executor, optimizer, profiles, ema):
    model.train()
    sums = torch.zeros(3, dtype=torch.float64, device='cuda')
    count = steps = 0
    if ema is not None:
        shadow = list(ema.parameters())
        live = [p.detach() for p in model.parameters()]
    for h, t, cross, labels, offsets in prefetch(tr, loader, executor):
        h, t, cross, labels, offsets = (v.cuda(non_blocking=True) for v in (h, t, cross, labels, offsets))
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            losses = training_objective(arm, model, h, t, cross, labels, offsets, profiles)
        losses[0].backward()
        optimizer.step()
        with torch.no_grad():
            if arm == 'c10':
                model.profile_gates.clamp_(0., PROFILE_GATE_MAX)
            if ema is not None:
                torch._foreach_lerp_(shadow, live, 1. - EMA_DECAY)
            sums.add_(torch.stack(losses), alpha=len(labels))
        count += len(labels)
        steps += 1
    if count != len(tr.rows):
        raise ValueError('Optimizer did not process the locked training rows')
    require_finite(sums, 'training losses')
    require_finite(torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()])), 'model parameters')
    loss, ce, auxiliary = (sums/count).tolist()
    record = dict(train_loss=loss, train_ce=ce, weighted_auxiliary=auxiliary, train_batches=steps,
                  ema_active=ema is not None)
    if arm == 'c10':
        record['role_gates'] = model.profile_gates.detach().tolist()
    return record


def fit(arm, seed, model, tr, va, compute, out, resume):
    profiles = profile_targets(tr) if arm == 'c10' else None
    rng = torch.Generator().manual_seed(seed)
    loader = tr.loader(FAST_BUDGET['batch_size'], rng)
    warm_loader = va.loader(FAST_BUDGET['evaluation_batch_size'])
    optimizer = make_optimizer(model, FAST_BUDGET, fast=True)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=FAST_BUDGET['lr_gamma'])
    first, best, best_val, stopped = restore_training(model, optimizer, scheduler, rng, out, resume)
    ema = None
    if arm == 'c11' and first > EMA_START:
        saved = torch.load(out/'last.pt', map_location='cpu', weights_only=True)
        ema = copy.deepcopy(model).requires_grad_(False).eval()
        ema.load_state_dict(saved['ema_state'], strict=True)
        del saved
    path = out/'history.jsonl'
    say(f'{arm} seed {seed} epoch start {first}')
    with ThreadPoolExecutor(max_workers=2) as executor, path.open('a', encoding='utf-8') as history:
        for epoch in range(first, (stopped or FAST_BUDGET['epochs']) + 1):
            start = perf_counter()
            if arm == 'c11' and epoch == EMA_START:
                ema = copy.deepcopy(model).requires_grad_(False).eval()
            lr = scheduler.get_last_lr()[0]
            record = train_epoch(arm, model, tr, loader, executor, optimizer, profiles, ema)
            train_seconds = perf_counter() - start
            val = None
            eligible = is_best = False
            if validation_due(epoch, True):
                evaluation = ema if ema is not None else model
                loss, p, y, _ = run_batches(evaluation, va, warm_loader, executor)
                val = dict(loss=loss, **compute(p, y))
                eligible = arm != 'c11' or ema is not None
                if eligible and (best_val is None or (val['F1'], -loss) > (best_val['F1'], -best_val['loss'])):
                    is_best, best_val = True, val
                    best = dict(arm=arm, seed=seed, protocol='fast', epoch=epoch, model_args=MODEL_ARGS,
                                class_ids=list(range(1, CLASSES + 1)), weight_kind='EMA' if ema else 'raw',
                                state_dict={key: v.detach().cpu() for key, v in evaluation.state_dict().items()})
                if eligible and epoch-best['epoch'] >= FAST_BUDGET['patience']:
                    stopped = epoch
            scheduler.step()
            record.update(epoch=epoch, lr=lr, train_seconds=train_seconds, seconds=perf_counter()-start,
                          validation=val, checkpoint_eligible=eligible, is_best=is_best, patience_trigger_epoch=stopped)
            atomic_checkpoint(out/'last.pt', dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                              scheduler=scheduler.state_dict(), best=best, best_validation=best_val,
                              patience_trigger_epoch=stopped, record=record, sampler_rng=rng.get_state(),
                              cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                              ema_state=ema.state_dict() if ema is not None else None))
            if is_best:
                atomic_checkpoint(out/'best.pt', best)
            history_line(history, record)
            say(f'{arm} seed {seed} epoch {epoch}/30 ' + json.dumps(record, allow_nan=False))
            if stopped is not None:
                break
    journal = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if [row['epoch'] for row in journal] != list(range(1, (stopped or FAST_BUDGET['epochs']) + 1)):
        raise ValueError('Epoch journal is incomplete')
    best_record = max((r for r in journal if r['checkpoint_eligible']),
                      key=lambda r: (r['validation']['F1'], -r['validation']['loss']))
    if (best_record['epoch'], best_record['validation']) != (best['epoch'], best_val):
        raise ValueError('Selected EMA or raw checkpoint differs from warm validation history')
    model.load_state_dict(best['state_dict'], strict=True)
    return best, best_val, stopped, journal


class TestReferences:
    def __init__(self, rows):
        self.rows = rows
        self.fingerprints = None
        self.sources = {}
        self.chemical = {}

    def anchor(self, seed, split):
        if seed in self.sources:
            return self.sources[seed]
        parts, audit, _, _, digest = split
        train, _, test = parts
        anchor = checked_anchor(seed, parts, audit, digest)
        folder = Path(anchor['folder'])
        if self.fingerprints is None:
            self.fingerprints, self.sizes = chemistry(drug_ids(self.rows))
        frame, _ = group_test_drugs(train, test, self.fingerprints, self.sizes)
        p = stage5a.load_scores(folder/'test-scores.npz', test)
        path = PREVIOUS/'outer-inputs'/f'seed-{seed}'/'reverse-logits.npz'
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['row'], test.index)
            if (str(saved['split_sha256']) != digest
                    or saved['checkpoint_sha256'][0] != anchor['files_sha256']['best.pt']):
                raise ValueError('Baseline reverse scores are linked to a different checkpoint or split')
            reverse = saved['baseline_reverse']
        if reverse.shape != p.shape or reverse.dtype != np.float32 or not np.isfinite(reverse).all():
            raise ValueError('Invalid archived baseline reverse logits')
        result = dict(anchor=anchor, frame=frame, classes=class_groups(train),
                      baseline_reverse_sha256=sha(path), parent={'Baseline': (None, reverse, p)})
        self.sources[seed] = result
        return result

    def with_a(self, arm, seed, split):
        train, _, test = split[0]
        out = folder_for(arm, seed)
        outer = self.anchor(seed, split)
        if seed not in self.chemical:
            accepted = read(stage5a.OUTPUT/'summary.json')['per_seed'][str(seed)]
            cache = stage5a.OUTPUT/f'seed-{seed}'/'chem-knn-test.npz'
            if (accepted['split_sha256'] != split[4]
                    or sha(cache) != accepted['source_scores_sha256']['chemical_votes']
                    or outer['anchor']['files_sha256']['test-scores.npz'] != accepted['source_scores_sha256']['Baseline']):
                raise ValueError('Stage 5A inputs for A* have changed')
            with np.load(cache, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['row'], test.index)
                if (str(saved['train_rows_sha256']) != hash_index(train)
                        or str(saved['split_sha256']) != split[4]):
                    raise ValueError('Chemical vote cache contains unrelated training rows')
                votes, active = saved['votes'], saved['active']
            frame = outer['frame'].copy()
            frame['cold_role'] = frame.cold_role.map({'head': 'tail', 'tail': 'head'})
            reverse_votes, reverse_active = stage5a.chemical_votes(train, frame, self.fingerprints)
            self.chemical[seed] = votes, active, reverse_votes, reverse_active, accepted['weight']
        v, m, rv, rm, weight = self.chemical[seed]
        p = stage5a.load_scores(out/'test-scores.npz', test)
        with np.load(out/'reverse-test-logits.npz', allow_pickle=False) as artifact:
            np.testing.assert_array_equal(artifact['row'], test.index)
            reverse = artifact['logits']
        _, reverse_base, baseline = outer['parent']['Baseline']
        parent = (None, stage5a.fuse(softmax(reverse_base.astype(np.float64), axis=1), rv, rm, weight),
                  stage5a.fuse(baseline, v, m, weight))
        p = stage5a.fuse(p, v, m, weight)
        p_reverse = stage5a.fuse(softmax(reverse.astype(np.float64), axis=1), rv, rm, weight)
        sliced = compare_scores(test, dict(outer, parent={'+A*': parent}), p, p_reverse, '+A*')
        store_npz(out/'a-preview-scores.npz', row=test.index.to_numpy(), y=test.Y.to_numpy(),
                  p=p, reverse_p=p_reverse)
        save_json(out/'a-preview.json', dict(weight_from_stage5a_inner_cold=weight, slices=sliced), identical=True)
        return sliced


def folder_for(arm, seed):
    return OUTPUT/arm/f'seed-{seed}'


def experiment(arm, seed, split, collate, compute, ontology, refs):
    parts, _, _, split_bytes, digest = split
    train, warm, test = parts
    out = folder_for(arm, seed)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = TrainRows(train, collate), IndexedRows(warm, collate)
    audit = training_audit(parts, tr)
    set_seed(seed)
    model = build_model(arm, ontology)
    settings = {
        'c10': dict(auxiliary_weight=PROFILE_WEIGHT, profile_pseudocount=PROFILE_PSEUDOCOUNT,
                    profile_dropout=.3, profile_input='mean of six interaction-conditioned endpoint readouts',
                    profile_gate_max=PROFILE_GATE_MAX, profile_gate_init=0.),
        'c11': dict(perturbation='one endpoint per pair with a shared channel mask over six readouts',
                    endpoint_dropout=ENDPOINT_DROP, ema_start_epoch=EMA_START, ema_decay=EMA_DECAY,
                    label_smoothing=0., class_bias=0., selection='EMA from epoch 10'),
        'c12': dict(auxiliary_weight=ONTOLOGY_WEIGHT, ontology_sha256=sha(OUTPUT/'ontology-map.json'),
                    feature='ordered endpoint means and their elementwise product',
                    inference='original 86 logits, auxiliary supervision only'),
    }[arm]
    config = dict(arm=arm, seed=seed, protocol='fast', **FAST_BUDGET, model_args=MODEL_ARGS,
                  optimizer='torch.optim.Adam(fused=True)', scheduler='ExponentialLR',
                  train_autocast='bfloat16', dtype='float32', tf32=False, split_sha256=digest,
                  parameters=sum(p.numel() for p in model.parameters()), backbone_parameters=BASELINE_PARAMS,
                  implementation_sha256=sha(Path(__file__)), objective=settings, split_audit=audit,
                  validation_epochs=[e for e in range(1,31) if validation_due(e, True)],
                  early_stopping='8 elapsed epochs since best eligible warm validation',
                  model_selection='warm Macro-F1, tie by unmodified CE')
    resume = (out/'config.json').exists()
    if (out/'split.json').exists():
        if sha(out/'split.json') != digest:
            raise ValueError('Existing run uses a different split')
    else:
        (out/'split.json').write_bytes(split_bytes)
    save_json(out/'config.json', config, identical=True)
    if (out/'metrics.json').exists():
        return read(out/'slice-metrics.json')['slices']
    best, val, stopped, journal = fit(arm, seed, model, tr, va, compute, out, resume)
    ti = IndexedRows(test, collate)
    with ThreadPoolExecutor(max_workers=2) as executor:
        validation = run_batches(model, va, va.loader(FAST_BUDGET['evaluation_batch_size']), executor, save_logits=True)
        _, vp, vy = write_scores(out, 'validation', warm, validation)
        np.testing.assert_allclose(compute(vp, vy)['F1'], val['F1'], atol=1e-4, rtol=0)
        evaluated = run_batches(model, ti, ti.loader(FAST_BUDGET['evaluation_batch_size']), executor, save_logits=True)
        loss, p, y = write_scores(out, 'test', test, evaluated)
        reverse = reverse_scores(model, ti, executor)
    store_npz(out/'reverse-test-logits.npz', row=test.index.to_numpy(), logits=reverse)
    ref = refs.anchor(seed, split)
    slices = compare_scores(test, ref, p, reverse, 'Baseline')
    overall = compute(p, y)
    for metric in ('F1', 'AUPR'):
        np.testing.assert_allclose(slices['All']['arm'][metric], overall[metric], atol=1e-10, rtol=0)
        np.testing.assert_allclose(slices['All']['baseline'][metric], ref['anchor']['test'][metric],
                                   atol=1e-10, rtol=0)
    overall['macro_recall'] = slices['All']['arm']['macro_recall']
    save_json(out/'slice-metrics.json', dict(slices=slices, split_sha256=digest,
              archived_scores_sha256=ref['anchor']['files_sha256']['test-scores.npz'],
              archived_reverse_sha256=ref['baseline_reverse_sha256']), identical=True)
    metrics = dict(arm=arm, seed=seed, best_epoch=best['epoch'], actual_epochs=len(journal),
                   validation=val, test=dict(loss=loss, **overall), weight_kind=best['weight_kind'],
                   patience_trigger_epoch=stopped, train_validation_seconds=sum(row['seconds'] for row in journal))
    if arm == 'c10':
        metrics['role_gates'] = model.profile_gates.detach().tolist()
    save_json(out/'metrics.json', metrics, identical=True)
    say(f'{arm} seed {seed} complete ' + json.dumps(dict(metrics=metrics, delta=slices['All']['delta']),
                                                    allow_nan=False))
    return slices


def select_finalists(screen):
    eligibility = {}
    for arm in ARMS:
        f1, ap = (screen[arm]['All']['delta'][metric] for metric in ('F1', 'AUPR'))
        strict = f1 > EPS and ap > EPS
        near = f1 >= SCREEN['clear_f1_gain'] and ap >= -SCREEN['max_ap_loss']
        eligibility[arm] = dict(delta_f1=f1, delta_ap=ap, strict=strict, near=near)
    ranked = sorted((arm for arm, item in eligibility.items() if item['strict'] or item['near']),
                    key=lambda arm: (eligibility[arm]['strict'],
                                     eligibility[arm]['delta_f1'] + eligibility[arm]['delta_ap'],
                                     eligibility[arm]['delta_f1']), reverse=True)
    return dict(policy=SCREEN, eligibility=eligibility, finalists=ranked[:SCREEN['finalists']])


def aggregate(per_seed):
    result = {}
    for group in SLICES:
        rows = [slices[group] for slices in per_seed.values()]
        result[group] = {
            **{side: {m: stage5a.mean_sd([item[side][m] for item in rows]) for m in SUMMARY_NAMES}
               for side in ('arm', 'baseline', 'delta')},
            **{k: stage5a.mean_sd([item[k] for item in rows])
               for k in ('collision', 'baseline_collision', 'delta_collision')},
        }
    return result


def leaderboard(reports, previews, selection):
    results = {}
    for arm, trials in reports.items():
        positives = [seed for seed, slices in trials.items()
                     if slices['All']['delta']['F1'] > EPS and slices['All']['delta']['AUPR'] > EPS]
        if len(positives) == len(SEEDS):
            verdict = '晋级'
        elif arm in selection['finalists'] and len(trials) < len(SEEDS):
            verdict = '三种子复验中'
        elif arm in selection['finalists']:
            verdict = '三种子未通过'
        else:
            verdict = 'seed-42 初筛淘汰'
        results[arm] = dict(seeds=list(trials), per_seed={str(k): v for k, v in trials.items()},
                            aggregate=aggregate(trials), verdict=verdict, dual_positive_seeds=positives)
        if previews.get(arm):
            results[arm]['a_preview'] = dict(per_seed={str(k): v for k, v in previews[arm].items()},
                                             aggregate=aggregate(previews[arm]))

    def pct(v, signed=False):
        return '—' if v is None else format(100*v, '+.2f' if signed else '.2f')

    def pm(v, signed=False):
        return pct(v['mean'], signed) if v['n'] < 2 else show(v, signed)

    def row(values):
        return '| ' + ' | '.join(map(str, values)) + ' |'

    def individual(name, seed, values):
        return row([name, seed, *(pct(values['arm'][m]) for m in SUMMARY_NAMES),
                    *(pct(values['delta'][m], True) for m in SUMMARY_NAMES),
                    pct(values['collision']), pct(values['delta_collision'], True)])

    def pooled(name, group, values):
        return row([name, group, *(pm(values['arm'][m]) for m in SUMMARY_NAMES),
                    *(pm(values['delta'][m], True) for m in SUMMARY_NAMES),
                    pm(values['collision']), pm(values['delta_collision'], True)])

    columns = ['F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall', '碰撞 %', 'Δ碰撞']
    baseline_seeds = {str(seed): {g: dict(trial[g]['baseline'], collision=trial[g]['baseline_collision'])
                                  for g in SLICES}
                      for trials in reports.values() for seed, trial in trials.items()}
    lines = ['# 阶段 5C · 任务内生机制赛马', '',
             '配对差值以百分点计。标准差为样本标准差。', '',
             '初筛允许 F1/AP 双升，或 F1 至少增加 0.25 pp 且 AP 最多下降 0.10 pp。'
             ' 双升优先，随后按两项增量之和排序，最多补跑两项。正式晋级要求三颗种子均双升。', '',
             '## 全量逐种子', '', row(['配置', '种子', *columns]), row(['---']*10)]
    for seed in SEEDS:
        if str(seed) not in baseline_seeds:
            continue
        b = baseline_seeds[str(seed)]['All']
        lines.append(row(['baseline_fast', seed, *(pct(b[m]) for m in SUMMARY_NAMES),
                          '—', '—', '—', pct(b['collision']), '—']))
        for arm in ARMS:
            if seed in reports[arm]:
                lines.append(individual(arm.upper(), seed, reports[arm][seed]['All']))
    lines.extend(['', '## 九切片配对汇总', '', row(['配置', '切片', *columns]), row(['---']*10)])
    for arm, info in results.items():
        name = f'{arm.upper()} ({len(info["seeds"])} 种子)'
        lines.extend(pooled(name, g, info['aggregate'][g]) for g in SLICES)
        if 'a_preview' in info:
            lines.extend(pooled(name + ' + A*', g, info['a_preview']['aggregate'][g]) for g in SLICES)
    if previews:
        lines.extend(['', '## 化学检索叠加逐种子', '', row(['配置', '种子', *columns]), row(['---']*10)])
        for arm, trials in previews.items():
            lines.extend(individual(arm.upper() + ' + A*', seed, values['All']) for seed, values in trials.items())
    lines.extend(['', '## 裁决', ''])
    for arm, info in results.items():
        lines.append(f'- **{arm.upper()}** {info["verdict"]}。已运行种子 {info["seeds"]}，'
                     f'双升种子 {info["dual_positive_seeds"]}。')
    save_json(OUTPUT/'leaderboard.json', dict(screen=selection, anchors=baseline_seeds, arms=results))
    pending = OUTPUT/'leaderboard.pending.md'
    pending.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    pending.replace(OUTPUT/'leaderboard.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke-all', action='store_true')
    mode.add_argument('--run-all', action='store_true')
    mode.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=42)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error('Stage 5C requires native CUDA BF16')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        ontology = load_ontology()
        save_json(OUTPUT/'ontology-map.json', ontology, identical=True)
        rows, collate, split_fn, compute = data()
        if args.smoke_all:
            split = locked_split(rows, split_fn, 42)
            for row in ontology['events']:
                say(f"{row['event']:02d} {row['mechanism']} / {row['polarity']} / {row['subject']}  {row['template']}")
            report = smoke(split[0], collate, ontology)
            save_json(OUTPUT/'smoke.json', dict(report, script_sha256=sha(Path(__file__)), split_sha256=split[4]))
            return
        refs = TestReferences(rows)
        if args.arm:
            split = locked_split(rows, split_fn, args.seed)
            experiment(args.arm, args.seed, split, collate, compute, ontology, refs)
            return
        split = locked_split(rows, split_fn, 42)
        report = read(OUTPUT/'smoke.json')
        if report['script_sha256'] != sha(Path(__file__)) or report['split_sha256'] != split[4]:
            raise ValueError('Run smoke-all for this exact implementation and split before screening')
        reports = {arm: {42: experiment(arm, 42, split, collate, compute, ontology, refs)} for arm in ARMS}
        selection = select_finalists({arm: trial[42] for arm, trial in reports.items()})
        save_json(OUTPUT/'screen-gate.json', selection, identical=True)
        say('Seed 42 gate ' + json.dumps(selection, allow_nan=False))
        previews = {}
        leaderboard(reports, previews, selection)
        if selection['finalists']:
            splits = {42: split, **{s: locked_split(rows, split_fn, s) for s in SEEDS[1:]}}
            for arm in selection['finalists']:
                for seed in SEEDS[1:]:
                    reports[arm][seed] = experiment(arm, seed, splits[seed], collate, compute, ontology, refs)
                    leaderboard(reports, previews, selection)
                previews[arm] = {seed: refs.with_a(arm, seed, splits[seed]) for seed in SEEDS}
                leaderboard(reports, previews, selection)
        say(f'Final leaderboard {OUTPUT}')


if __name__ == '__main__':
    main()

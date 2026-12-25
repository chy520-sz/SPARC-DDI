"""Phase 4C decoder and tail-controlled coverage race on the locked fast split."""
import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from threadpoolctl import threadpool_limits
from torch import nn

from run_v2_existence_probes import data, read, sha, write
from run_v2_race_b import (
    BASELINE_PARAMS, FAST_BUDGET, FAST_OUTPUT, MODEL_ARGS, SUMMARY_NAMES, FastHDN, IndexedRows,
    joint_classify, locked_split, make_optimizer, require_finite, run_batches, say, set_seed,
    validation_due, write_scores,
)
from run_v2_race_c import (
    ANCHOR, OUTPUT as C_OUTPUT, SEED, SLICES, ColdEvaluation, TrainRows,
    baseline_lock, c2_fp_statistics, evaluate_directions, fit, objective, rate, reverse_artifact, table,
)
from train_ddi86 import HDN_DDI, make_loader

OUTPUT = FAST_OUTPUT.with_name('race_b_v2_fast')
B_ARMS = ('b6', 'b7', 'b8', 'b9', 'b10')
ARMS = (*B_ARMS, 'c2_fp')
C2_ARCHIVE = C_OUTPUT / 'c2' / f'seed-{SEED}'
B4_ARCHIVE = FAST_OUTPUT / 'b4' / f'seed-{SEED}'
TAU_INIT = 20.
K, RANK, ROUTES = 24, 16, 8
DETAILS = {
    'b6': 'Original RESCAL with joint-depth softmax and a positive learned logit scale.',
    'b7': '24 shared asymmetric rank-16 relation bases with class mixtures and unit Frobenius norms.',
    'b8': 'Shared dense relation backbone plus class-specific asymmetric rank-8 corrections.',
    'b9': 'Eight pair-conditioned depth distributions with per-event mixture weights and shared asymmetric bases.',
    'b10': 'Exact B4 historical BRICS/virtual readout with the B9 routed shared-basis decoder.',
    'c2_fp': 'Original C2 objective with additive coverage smoothing 5 and log-prior strength 0.18.',
}
REFERENCES = {
    'b7': 'https://proceedings.mlr.press/v238/peshekhonov24a.html',
    'b8': 'https://proceedings.iclr.cc/paper_files/paper/2024/hash/154926e0b66e2b2a8c1120852f31a12d-Abstract-Conference.html',
    'b9': 'https://arxiv.org/abs/2410.13077',
    'b10': 'https://proceedings.iclr.cc/paper_files/paper/2026/hash/dc7e874d3caaa4c5a020c1c80cdfb403-Abstract-Conference.html',
}


class DepthSoftmax(nn.Module):
    """Normalize over the full directed depth-pair grid for each channel."""

    def __init__(self, original, routes):
        super().__init__()
        self.original = original
        self.routes = routes
        self.extra_directions = None
        if routes > 1:
            self.extra_directions = nn.Parameter(torch.empty(routes - 1, original.a.numel()))
            nn.init.xavier_uniform_(self.extra_directions)

    def raw(self, head, tail):
        if self.routes == 1:
            return self.original(head, tail)[:, None]
        layer = self.original
        keys, queries = head @ layer.w_k, tail @ layer.w_q
        activations = torch.tanh(keys.unsqueeze(-2) + queries.unsqueeze(-3) + layer.bias)
        channels = torch.cat((layer.a[None], self.extra_directions), dim=0)
        return F.linear(activations, channels).permute(0, 3, 1, 2)

    @staticmethod
    def normalize(affinity):
        return affinity.flatten(start_dim=2).softmax(dim=-1, dtype=torch.float32).reshape_as(affinity)

    def forward(self, head, tail):
        return self.normalize(self.raw(head, tail))


class ScaledDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(math.expm1(TAU_INIT))))

    def temperature(self):
        return F.softplus(self.log_tau)

    def forward(self, heads, tails, relations, alpha):
        return self.score_all(heads, tails, alpha).gather(1, relations.reshape(-1, 1)).squeeze(1)


class ScaledFullRESCAL(ScaledDecoder):
    def __init__(self, original):
        super().__init__()
        self.original = original

    def relation_matrices(self):
        return F.normalize(self.original.rel_emb.weight, dim=1).reshape(86, 128, 128)

    def score_all(self, heads, tails, alpha):
        return self.temperature() * self.original.score_all(heads, tails, alpha[:, 0])


class SharedBasisRESCAL(ScaledDecoder):
    """Score projected depth features, then mix bases and attention channels."""

    def __init__(self, routes):
        super().__init__()
        self.left = nn.Parameter(torch.randn(128, K, RANK) / math.sqrt(128))
        self.right = nn.Parameter(torch.randn(128, K, RANK) / math.sqrt(128))
        self.coefficients = nn.Parameter(torch.empty(86, K))
        nn.init.xavier_uniform_(self.coefficients)
        self.route_logits = nn.Parameter(torch.randn(86, routes) * .15) if routes > 1 else None

    def basis_matrices(self):
        return self.left.permute(1, 0, 2) @ self.right.permute(1, 2, 0)

    def relation_matrices(self):
        raw = self.coefficients @ self.basis_matrices().flatten(1)
        return F.normalize(raw, dim=1).reshape(86, 128, 128)

    def unit_coefficients(self):
        with torch.amp.autocast('cuda', enabled=False):
            left, right = self.left.flatten(1), self.right.flatten(1)
            left_gram = (left.T @ left).reshape(K, RANK, K, RANK)
            right_gram = (right.T @ right).reshape(K, RANK, K, RANK)
            basis_gram = (left_gram * right_gram).sum((1, 3))
            coefficients = self.coefficients
            norm_sq = ((coefficients @ basis_gram) * coefficients).sum(1, keepdim=True)
            return coefficients * norm_sq.clamp_min(1e-10).rsqrt()

    def route_weights(self):
        return self.route_logits.softmax(dim=1) if self.route_logits is not None else None

    def score_all(self, heads, tails, alpha):
        batch, depth, _ = heads.shape
        head = (F.normalize(heads, dim=-1) @ self.left.flatten(1)).reshape(batch, depth, K, RANK)
        tail = (F.normalize(tails, dim=-1) @ self.right.flatten(1)).reshape(batch, depth, K, RANK)
        per_basis = head.transpose(1, 2) @ tail.permute(0, 2, 3, 1)
        by_route = alpha.flatten(2) @ per_basis.flatten(2).transpose(1, 2)
        scores = F.linear(by_route, self.unit_coefficients())
        if self.route_logits is None:
            return self.temperature() * scores[:, 0]
        return self.temperature() * (scores * self.route_weights().T.to(scores.dtype)).sum(1)


class SharedPlusResidualRESCAL(ScaledDecoder):
    def __init__(self):
        super().__init__()
        self.shared = nn.Parameter(torch.randn(128, 128) / 128)
        self.left = nn.Parameter(torch.randn(86, 128, 8) / math.sqrt(128))
        self.right = nn.Parameter(torch.randn(86, 128, 8) / math.sqrt(128))
        self.log_scale = nn.Parameter(torch.full((86,), math.log(math.expm1(.35))))

    def relation_matrices(self):
        with torch.amp.autocast('cuda', enabled=False):
            residual = self.left @ self.right.transpose(1, 2)
            full = self.shared[None] + F.softplus(self.log_scale)[:, None, None] * residual
            return F.normalize(full.flatten(1), dim=1).reshape(86, 128, 128)

    def score_all(self, heads, tails, alpha):
        h, t = F.normalize(heads, dim=-1), F.normalize(tails, dim=-1)
        pair = h.transpose(1, 2) @ (alpha[:, 0] @ t)
        return self.temperature() * F.linear(pair.flatten(1), self.relation_matrices().flatten(1))


def build_model(arm):
    set_seed(SEED)
    model = FastHDN('b4', **MODEL_ARGS) if arm == 'b10' else HDN_DDI(**MODEL_ARGS)
    if arm in B_ARMS:
        routes = ROUTES if arm in ('b9', 'b10') else 1
        model.co_attention = DepthSoftmax(model.co_attention, routes)
        if arm == 'b6':
            model.KGE = ScaledFullRESCAL(model.KGE)
        elif arm == 'b8':
            model.KGE = SharedPlusResidualRESCAL()
        else:
            model.KGE = SharedBasisRESCAL(routes)
    return model.cuda()


def counts(model):
    total = sum(p.numel() for p in model.parameters())
    relation = sum(p.numel() for p in model.KGE.parameters())
    attention = sum(p.numel() for p in model.co_attention.parameters())
    return dict(parameters=total, parameter_delta=total-BASELINE_PARAMS,
                parameter_reduction_fraction=1-total/BASELINE_PARAMS,
                relation_and_temperature_parameters=relation, attention_parameters=attention,
                decoder_parameters=relation+attention, decoder_parameter_fraction=(relation+attention)/total)


def output_for(arm):
    return (C_OUTPUT if arm == 'c2_fp' else OUTPUT) / arm / f'seed-{SEED}'


@torch.no_grad()
def check_dense_identity(model):
    torch.manual_seed(SEED)
    h, t = torch.randn(2, 6, 128, device='cuda'), torch.randn(2, 6, 128, device='cuda')
    alpha = model.co_attention(h, t)
    torch.testing.assert_close(alpha.sum((2, 3)), torch.ones_like(alpha[:, :, 0, 0]), atol=3e-7, rtol=0)
    decoder = model.KGE
    matrices = decoder.relation_matrices()
    torch.testing.assert_close(matrices.flatten(1).norm(dim=1), torch.ones(86, device='cuda'), atol=2e-6, rtol=0)
    if isinstance(decoder, SharedBasisRESCAL):
        torch.testing.assert_close(decoder.unit_coefficients() @ decoder.basis_matrices().flatten(1), matrices.flatten(1),
                                   atol=2e-7, rtol=1e-5)
    if isinstance(decoder, SharedBasisRESCAL) and decoder.route_logits is not None:
        router = decoder.route_weights()
        torch.testing.assert_close(router.sum(1), torch.ones(86, device='cuda'), atol=2e-7, rtol=0)
        class_alpha = torch.einsum('cm,bmij->bcij', router, alpha)
    else:
        class_alpha = alpha
    direct = torch.einsum('bid,cdk,bjk->bcij', F.normalize(h, dim=-1), matrices, F.normalize(t, dim=-1))
    expected = decoder.temperature() * (direct * class_alpha).sum((2, 3))
    actual = decoder.score_all(h, t, alpha)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=5e-5)
    return float((actual-expected).abs().max())


def smoke_all(train, collate, train_stats, lock):
    set_seed(SEED)
    reference = HDN_DDI(**MODEL_ARGS).state_dict()
    data = TrainRows(train, collate)
    offsets = torch.as_tensor(np.random.default_rng(SEED).choice(len(train), size=64, replace=False))
    for arm in ARMS:
        model = build_model(arm)
        actual_count = counts(model)
        if arm in ('b6', 'b7', 'b8', 'b9'):
            for name, parameter in model.state_dict().items():
                if not name.startswith(('KGE.', 'co_attention.')):
                    torch.testing.assert_close(parameter.cpu(), reference[name], rtol=0, atol=0)
        if arm == 'b6':
            torch.testing.assert_close(model.KGE.original.rel_emb.weight.cpu(), reference['KGE.rel_emb.weight'], atol=0, rtol=0)
        if arm == 'c2_fp' and actual_count['parameters'] != BASELINE_PARAMS:
            raise ValueError('C2_fp must use the original model')
        dense_error = check_dense_identity(model) if arm in B_ARMS else None
        model.train()
        torch.manual_seed(SEED)
        optimizer = make_optimizer(model, FAST_BUDGET, fast=True)
        precision = []
        for amp in (False, True):
            optimizer.zero_grad(set_to_none=True)
            h, t, cross, y, ids = (v.cuda() for v in data.batch(offsets))
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                loss, logits, _ = objective(arm, model, train_stats, ids, y, graphs=(h, t, cross))
            if logits.shape != (len(y), 86) or loss.dtype != torch.float32:
                raise ValueError(f'{arm} unexpected logits shape or loss dtype')
            require_finite(logits, f'{arm} smoke logits')
            require_finite(loss, f'{arm} smoke loss')
            loss.backward()
            gradients = [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]
            missing = [name for name, p in model.named_parameters() if p.grad is None and '.readout.' not in name]
            if missing:
                raise ValueError(f'{arm} missing gradient: {missing}')
            for name, grad in gradients:
                require_finite(grad, f'{arm} gradient {name}')
            if not amp and logits.dtype != torch.float32:
                raise ValueError('FP32 inference contract violated')
            precision.append(dict(autocast='bf16' if amp else 'off', logits_dtype=str(logits.dtype),
                                  gradient_tensors=len(gradients), loss=loss.item()))
            if amp:
                optimizer.step()
                require_finite(torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()])),
                               f'{arm} smoke parameters after optimizer step')
        record = dict(arm=arm, seed=SEED, split_sha256=lock['split_sha256'], passed=True, **actual_count,
                      dense_contraction_max_abs_error=dense_error, precision=precision)
        if arm in B_ARMS:
            record['decoder_diagnostics_smoke'] = decoder_check(model, train.iloc[offsets.numpy()], collate)
        if arm == 'c2_fp':
            offsets_fp = train_stats.meta['offset']
            record['coverage_prior'] = dict(tau=.18, smoothing=5., class_offsets=offsets_fp,
                                            min=min(offsets_fp), max=max(offsets_fp), span=float(np.ptp(offsets_fp)),
                                            original_c2_span=float(np.ptp(train_stats.meta['original_c2_offset'])))
        out = output_for(arm)
        out.mkdir(parents=True, exist_ok=True)
        if not (out / 'smoke.json').exists():
            write(out / 'smoke.json', record)
        say('smoke ' + json.dumps(record, allow_nan=False))


def distribution(values):
    a = values.detach().float().cpu().numpy().ravel()
    return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.quantile(a, .95)),
                min=float(a.min()), max=float(a.max()))


@torch.inference_mode()
def decoder_check(model, test, collate):
    sample = test.sample(n=min(2000, len(test)), random_state=SEED).sort_index()
    raw, probs, class_probs, logit_sd = [], [], [], []
    model.eval()
    for h, t, cross, _ in make_loader(sample, collate, 128):
        head, tail, _ = model.encode(h.cuda(), t.cuda(), cross.cuda())
        affinity = model.co_attention.raw(head, tail)
        alpha = model.co_attention.normalize(affinity)
        raw.append(affinity.flatten(2).abs().sum(2))
        probs.append(alpha.flatten(2))
        logit_sd.append(model.KGE.score_all(head, tail, alpha).std(dim=1, unbiased=False))
        if isinstance(model.KGE, SharedBasisRESCAL) and model.KGE.route_logits is not None:
            class_probs.append(torch.einsum('cm,bmi->bci', model.KGE.route_weights(), alpha.flatten(2)))
    p, raw, logit_sd = map(torch.cat, (probs, raw, logit_sd))
    require_finite(p, 'decoder attention probabilities')
    require_finite(logit_sd, 'decoder logit scales')
    tau = model.KGE.temperature().item()

    def entropy(values):
        return -(values * values.clamp_min(1e-30).log()).sum(-1) / math.log(values.shape[-1])

    result = dict(seed=SEED, rows=len(sample), sample_row_sha256=hashlib.sha256(sample.index.to_numpy(dtype='<i8').tobytes()).hexdigest(),
                  attention_channels=model.co_attention.routes, learned_tau=tau, tau_initial=TAU_INIT, **counts(model),
                  raw_affinity_l1=distribution(raw), attention_l1=distribution(p.abs().sum(-1)),
                  scaled_attention_l1=distribution(tau * p.abs().sum(-1)),
                  attention_entropy_normalized=distribution(entropy(p)), per_pair_logit_sd=distribution(logit_sd))
    if class_probs:
        mixture = torch.cat(class_probs)
        route = model.KGE.route_weights()
        result.update(event_attention_l1=distribution(mixture.abs().sum(-1)),
                      event_attention_entropy_normalized=distribution(entropy(mixture)),
                      event_route_weights=route.cpu().tolist(),
                      event_route_entropy_normalized=distribution(entropy(route)),
                      event_attention_std_across_events=distribution(mixture.std(dim=1, unbiased=False)))
    return result


def archive_c2(lock, train_stats):
    cfg, old, slices = (read(C2_ARCHIVE / name) for name in ('config.json', 'metrics.json', 'slice-metrics.json'))
    if (cfg['baseline_fast'] != lock or tuple(cfg['objective_settings'][key] for key in ('prior_tau', 'weighted_shortcut', 'weighted_antisym'))
            != (.25, 0., 0.) or slices['archived_scores_sha256'] != lock['files_sha256']['test-scores.npz']):
        raise ValueError('C2 archive is inconsistent with baseline_fast')
    np.testing.assert_allclose(cfg['train_statistics']['offset'], train_stats.meta['original_c2_offset'], atol=1e-12, rtol=0)
    files = {name: sha(C2_ARCHIVE / name) for name in ('metrics.json', 'test-scores.npz', 'slice-metrics.json', 'c-diagnostics.json')}
    return dict(path=str(C2_ARCHIVE), files_sha256=files, metrics=old['test'], slices=slices['slices'])


def tail_errors(train, y, p):
    from run_v2_existence_probes import class_groups

    masks = class_groups(train)
    tail = masks['Tail']
    predicted = p.argmax(1)
    false_tail = tail[predicted] & ~tail[y]
    n = int((~tail[y]).sum())
    return dict(classes=(np.flatnonzero(tail)+1).tolist(), non_tail_rows=n,
                non_tail_predicted_tail=int(false_tail.sum()), non_tail_false_positive_rate=float(false_tail.sum()/n))


def config_for(arm, model, stats, lock, c2_lock):
    fast = dict(FAST_BUDGET)
    parameters = counts(model)
    config = dict(arm=arm, seed=SEED, protocol='fast', phase='4C', **fast, **parameters, model_args=MODEL_ARGS,
                  split_sha256=lock['split_sha256'], baseline_fast=lock, description=DETAILS[arm],
                  source_inspiration=REFERENCES.get(arm),
                  dtype='float32', train_autocast='bfloat16', tf32=False, optimizer='torch.optim.Adam(fused=True)',
                  scheduler='ExponentialLR', patience_action='stop immediately',
                  checkpoint_rule='warm-val Macro-F1 then lower float32 CE',
                  validation_epochs=[e for e in range(1, fast['epochs']+1) if validation_due(e, True)],
                  train_local_ops='disjoint graph union', device=torch.cuda.get_device_name(),
                  python=sys.executable, torch=str(torch.__version__), pyg=torch_geometric.__version__,
                  source_sha256={Path(__file__).name: sha(Path(__file__)),
                                 'run_v2_race_c.py': sha(Path(__file__).with_name('run_v2_race_c.py')),
                                 **lock['original_sources_sha256']})
    if arm in B_ARMS:
        config.update(tau_initial=TAU_INIT, routes=ROUTES if arm in ('b9', 'b10') else 1,
                      bases=K if arm in ('b7', 'b9', 'b10') else None,
                      factor_rank=8 if arm == 'b8' else RANK if arm in ('b7', 'b9', 'b10') else None,
                      readout='b4 historical BRICS/virtual fusion' if arm == 'b10' else 'original HDN')
    else:
        config.update(coverage_prior=dict(tau=.18, smoothing=5., statistics=stats.meta),
                      original_c2=dict(path=c2_lock['path'], files_sha256=c2_lock['files_sha256']))
    return config


def run(arm, train, warm, test, collate, stats, lock, c2_lock, evaluator, compute, split_bytes):
    from run_v2_existence_probes import class_groups
    from run_v2_race_b import slice_score

    out = output_for(arm)
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(arm)
    config = config_for(arm, model, stats, lock, c2_lock)
    resume = (out / 'config.json').exists()
    if resume:
        original_config = read(out / 'config.json')
        equivalent = dict(config)
        if (out / 'last.pt').exists():
            state = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
            if state['record']['epoch'] == (state['patience_trigger_epoch'] or FAST_BUDGET['epochs']):
                # Export can recover under an updated reporter once no more epochs
                # are eligible. Keep the actual training provenance in config.json.
                reporter = Path(__file__).name
                equivalent['source_sha256'] = dict(config['source_sha256'])
                equivalent['source_sha256'][reporter] = original_config['source_sha256'][reporter]
            del state
        if equivalent != original_config or (out / 'split.json').read_bytes() != split_bytes:
            raise ValueError(f'{arm} cannot resume a different experiment')
    else:
        path = out / 'split.json'
        if path.exists() and path.read_bytes() != split_bytes:
            raise ValueError(f'{arm} split mismatch')
        if not path.exists():
            with path.open('xb') as handle:
                handle.write(split_bytes)
        write(out / 'config.json', config)
    say(f'{arm} seed {SEED} begin params={config["parameters"]:,} at {out}')
    tr, va, te = TrainRows(train, collate), IndexedRows(warm, collate), IndexedRows(test, collate)
    best, validation, stopped, journal = fit(arm, model, stats, tr, va, out, compute, resume)
    say(f'{arm} selected {best}/{len(journal)}; exporting fixed-checkpoint scores')
    with ThreadPoolExecutor(max_workers=2) as executor:
        evaluator.prepare(executor)
        val = run_batches(model, va, va.loader(FAST_BUDGET['evaluation_batch_size']), executor, save_logits=True)
        if arm == 'c2_fp':
            final, reverse = evaluate_directions(model, te, executor)
        else:
            final = run_batches(model, te, te.loader(FAST_BUDGET['evaluation_batch_size']), executor, save_logits=True)
    _, vp, vy = write_scores(out, 'validation', warm, val)
    test_ce, p, y = write_scores(out, 'test', test, final)
    val_f1 = compute(vp, vy)['F1']
    np.testing.assert_allclose(val_f1, validation['F1'], atol=1e-4, rtol=0)
    test_scores = dict(loss=test_ce, **compute(p, y))
    diagnostics = {}
    if arm == 'c2_fp':
        reverse = reverse_artifact(out, test, reverse)
        slices, mechanisms = evaluator.compare(p, y, reverse)
        fp = {'c2_fp': tail_errors(train, y, p)}
        for name, folder in [('baseline_fast', ANCHOR), ('c2', C2_ARCHIVE)]:
            with np.load(folder / 'test-scores.npz', allow_pickle=False) as stored:
                np.testing.assert_array_equal(stored['row'], test.index)
                np.testing.assert_array_equal(stored['y'], y)
                fp[name] = tail_errors(train, y, stored['p'])
        versus_c2 = {name: {key: row['arm'][key]-c2_lock['slices'][name]['arm'][key] for key in SUMMARY_NAMES}
                     for name, row in slices.items()}
        diagnostics['c-diagnostics.json'] = dict(arm=arm, seed=SEED, anchor=lock, slices=slices, mechanisms=mechanisms,
                                                 tail_false_positives=fp, vs_c2=versus_c2)
    else:
        scored = slice_score(p, y, evaluator.frame, class_groups(train))
        baseline = evaluator.baseline_slices
        slices = {key: dict(arm=measured, baseline=baseline[key],
                            delta={metric: measured[metric]-baseline[key][metric] for metric in SUMMARY_NAMES})
                  for key, measured in scored.items()}
        diagnostics['decoder-check.json'] = decoder_check(model, test, collate)
    np.testing.assert_allclose([test_scores['F1'], test_scores['AUPR']],
                               [slices['All']['arm'][key] for key in ('F1', 'AUPR')], atol=1e-12, rtol=0)
    diagnostics['slice-metrics.json'] = dict(arm=arm, seed=SEED, protocol='fast', reference='baseline_fast',
                                             archived_scores_sha256=lock['files_sha256']['test-scores.npz'],
                                             archived_metrics=lock['metrics'], slices=slices)
    for name, result in diagnostics.items():
        if not (out / name).exists():
            write(out / name, result)
    metrics = dict(arm=arm, seed=SEED, phase='4C', protocol='fast', best_epoch=best, actual_epochs=len(journal),
                   patience_trigger_epoch=stopped, validation=validation, test=test_scores,
                   evaluated_rows=dict(validation=len(vy), test=len(y)),
                   train_compute_seconds=sum(row['seconds'] for row in journal),
                   export_source_sha256=sha(Path(__file__)))
    write(out / 'metrics.json', metrics)
    primary = diagnostics.get('decoder-check.json', {})
    say(f'{arm} complete ' + json.dumps(dict(**metrics, delta=slices['All']['delta'],
        g3_delta=slices['G3']['delta'], tail_delta=slices['Tail']['delta'],
        learned_tau=primary.get('learned_tau'), decoder_fraction=primary.get('decoder_parameter_fraction'),
        tail_false_positives=diagnostics.get('c-diagnostics.json', {}).get('tail_false_positives')), allow_nan=False))


def leaderboard(lock, c2_lock):
    if any(not (output_for(arm) / 'metrics.json').exists() for arm in ARMS):
        return
    entries = {}
    for arm in ARMS:
        out = output_for(arm)
        config = read(out / 'config.json')
        metrics = read(out / 'metrics.json')
        slices = read(out / 'slice-metrics.json')
        diag = read(out / ('decoder-check.json' if arm in B_ARMS else 'c-diagnostics.json'))
        if (config['baseline_fast'] != lock or slices['archived_scores_sha256'] != lock['files_sha256']['test-scores.npz']
                or not set(slices['slices']) == set(SLICES)):
            raise ValueError(f'{arm} used a different leaderboard reference')
        delta = slices['slices']['All']['delta']
        entries[arm] = dict(metrics=metrics, slices=slices['slices'], diagnostics=diag,
                            parameters=config['parameters'], parameter_reduction=config['parameter_reduction_fraction'],
                            dual_improvement=delta['F1'] > 0 and delta['AUPR'] > 0)
    b4 = read(B4_ARCHIVE / 'slice-metrics.json')
    if b4['archived_scores_sha256'] != lock['files_sha256']['test-scores.npz']:
        raise ValueError('B4 uses a different baseline')
    contrasts = {}
    for pair, base in [('B10 minus B9', entries['b9']['slices']), ('B10 minus B4', b4['slices'])]:
        contrasts[pair] = {key: {m: entries['b10']['slices'][key]['arm'][m]-base[key]['arm'][m]
                                 for m in SUMMARY_NAMES} for key in SLICES}
    lines = ['# 阶段 4C · 解码器重构和 C2 尾类误报控制', '',
             'seed 42。同一加速协议、同一测试切分。F1 和 AP 同时高于 baseline_fast 记为全量双升。', '',
             '## 全量总榜', '']
    base = lock['metrics']
    rows = [('baseline_fast', '30 / 30', f'{BASELINE_PARAMS:,}', '—', rate(base['F1']), rate(base['AUPR']),
             '—', '—', '对照')]
    rows.append(('C2（归档）', '26 / 30', f'{BASELINE_PARAMS:,}', '—', rate(c2_lock['metrics']['F1']),
                 rate(c2_lock['metrics']['AUPR']), rate(c2_lock['slices']['All']['delta']['F1'], True),
                 rate(c2_lock['slices']['All']['delta']['AUPR'], True), '历史对照'))
    order = sorted(ARMS, key=lambda arm: -entries[arm]['metrics']['test']['F1'])
    for arm in order:
        e = entries[arm]
        m, d = e['metrics'], e['slices']['All']['delta']
        rows.append((arm.upper(), f"{m['best_epoch']} / {m['actual_epochs']}", f"{e['parameters']:,}",
                     rate(e['parameter_reduction']), rate(m['test']['F1']), rate(m['test']['AUPR']),
                     rate(d['F1'], True), rate(d['AUPR'], True), '双升' if e['dual_improvement'] else '未双升'))
    table(lines, ['模型', '最佳轮 / 实际轮', '参数', '参数减少 %', 'F1 %', 'AP %', 'ΔF1 pp', 'ΔAP pp', '判定'], rows)
    lines.extend(['', '## 九个切片的配对指标', ''])
    rows = []
    for arm in order:
        for group in SLICES:
            row = entries[arm]['slices'][group]
            rows.append((arm.upper(), group, *(rate(row['arm'][m]) for m in SUMMARY_NAMES),
                         *(rate(row['delta'][m], True) for m in SUMMARY_NAMES)))
    table(lines, ['模型', '切片', 'F1 %', 'AP %', 'Recall %', 'ΔF1 pp', 'ΔAP pp', 'ΔRecall pp'], rows)
    lines.extend(['', '## 解码器复诊', '',
                  'CoAttention 熵按 36 个深度位置归一化。有效 L1 为独立温度乘以归一化后的权重 L1。', ''])
    table(lines, ['模型', '路由数', '原始亲和 L1 中位', '归一化 L1 中位', '归一化熵均值',
                  'τ', '有效 L1 中位', '解码器参数占比 %', '每对 logits SD 中位'],
          [(arm.upper(), g['attention_channels'], f"{g['raw_affinity_l1']['median']:.3f}",
            f"{g['attention_l1']['median']:.4f}",
            f"{g.get('event_attention_entropy_normalized',g['attention_entropy_normalized'])['mean']:.4f}",
            f"{g['learned_tau']:.3f}", f"{g['scaled_attention_l1']['median']:.3f}",
            rate(g['decoder_parameter_fraction']), f"{g['per_pair_logit_sd']['median']:.3f}")
           for arm in B_ARMS for g in [entries[arm]['diagnostics']]])
    lines.extend(['', '## B10 协同对照', ''])
    table(lines, ['比较', '切片', 'ΔF1 pp', 'ΔAP pp'],
          [(k, g, rate(v[g]['F1'], True), rate(v[g]['AUPR'], True))
           for k, v in contrasts.items() for g in ('All', 'G3', 'Tail', 'Head-cold')])
    cp = entries['c2_fp']['diagnostics']
    lines.extend(['', '## C2_fp 尾类误报与原 C2 对照', ''])
    table(lines, ['模型', '非 Tail 行数', '非 Tail 误报 Tail', '误报率 %'],
          [(name, f['non_tail_rows'], f['non_tail_predicted_tail'], rate(f['non_tail_false_positive_rate']))
           for name, f in cp['tail_false_positives'].items()])
    lines.append('')
    table(lines, ['切片', '相对原 C2 ΔF1 pp', 'ΔAP pp', 'ΔRecall pp'],
          [(key, *(rate(cp['vs_c2'][key][metric], True) for metric in SUMMARY_NAMES)) for key in SLICES])
    payload = dict(seed=SEED, protocol='fast', baseline_fast=lock, original_c2=c2_lock,
                   order_by_f1=order, arms=entries, b10_contrasts=contrasts)
    if not (OUTPUT / 'leaderboard.json').exists():
        write(OUTPUT / 'leaderboard.json', payload)
    if not (OUTPUT / 'leaderboard.md').exists():
        with (OUTPUT / 'leaderboard.md').open('x', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')
    say(f'Leaderboard complete {OUTPUT / "leaderboard.md"}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--arm', choices=ARMS)
    mode.add_argument('--smoke-all', action='store_true')
    mode.add_argument('--run-all', action='store_true')
    parser.add_argument('--seed', type=int, default=SEED, choices=(SEED,))
    parser.add_argument('--protocol', choices=('fast',), default='fast')
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error('Native CUDA BF16 is required')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with threadpool_limits(limits=4):
        rows, collate, split_fn, compute = data()
        splits, audit, split_path, split_bytes, digest = locked_split(rows, split_fn, SEED)
        train, warm, test = splits
        anchor = baseline_lock(splits, split_path, digest)
        anchor['original_row_hash'] = audit['row_index_sha256']['train']
        train_stats = c2_fp_statistics(train)
        if train_stats.meta['row_index_sha256'] != anchor['original_row_hash']:
            raise ValueError('The objective statistics must come from the exact outer train')
        c2_lock = archive_c2(anchor, train_stats)
        if args.smoke_all:
            smoke_all(train, collate, train_stats, anchor)
        else:
            evaluator = ColdEvaluation(train, test, collate, train_stats, anchor)
            for arm in ARMS if args.run_all else (args.arm,):
                if not (output_for(arm) / 'metrics.json').exists():
                    run(arm, train, warm, test, collate, train_stats, anchor, c2_lock, evaluator, compute, split_bytes)
            leaderboard(anchor, c2_lock)


if __name__ == '__main__':
    main()

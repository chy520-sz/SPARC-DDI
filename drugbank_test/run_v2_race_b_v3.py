"""Phase 4D virtual-node readout pilots and seed-complete C2 replication."""
import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import _project
from sparc_ddi.targets import target_matrix, fit_target_transform

from sparc_ddi.encoder import AnchorHDN
from sparc_ddi.config import SHALLOW, WIDTH, DROP, BIO_ALIGN, GATE_LIMIT
from sparc_ddi.training import anchor_train_epoch
import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from threadpoolctl import threadpool_limits

import run_v2_race_b as race_b
import run_v2_race_c as race_c
from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from p8_mechanism_sources import bio2rdf
from run_v2_existence_probes import class_groups, data, row_groups, sha, read, write
from run_v2_race_b import (
    BASELINE_PARAMS, FAST_BUDGET, FAST_OUTPUT, MODEL_ARGS, SUMMARY_NAMES, IndexedRows,
    atomic_checkpoint, history_line, locked_split, make_optimizer, require_finite,
    run_batches, say, set_seed, slice_score, validation_due, write_scores,
)
from train_ddi86 import HDN_DDI

OUTPUT = FAST_OUTPUT.with_name('race_b_v3_fast')
SEEDS = (42, 1002, 1005)
B_ARMS = ('b11', 'b12')
C_OUTPUT = race_c.OUTPUT
ARCHIVE = FAST_OUTPUT.parents[1] / 'frozen-three-seeds'
P8 = FAST_OUTPUT.parents[1] / 'p8-mechanism/fusion-confirmation/protocol.json'
PARTITIONS = ('train', 'validation', 'test')


def hash_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def ids_hash(ids):
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()


class Assets:
    def __init__(self, parts, collate):
        self.parts = parts
        self.drugs = list(collate.drug_indices)
        self.fingerprints, self.sizes = chemistry(set(self.drugs))
        self.morgan = torch.tensor(np.stack([np.asarray(self.fingerprints[d], dtype=np.float32)
                                             for d in self.drugs]), device='cuda')
        self.chemistry_lock = dict(source='locked HDN graph SMILES', radius=2, bits=2048, include_chirality=True,
                                   ordered_drugs_sha256=hash_array(np.asarray(self.drugs, dtype='<U7')),
                                   fingerprint_sha256=hash_array(self.morgan.cpu().numpy()))
        self.target_audit = None
        self._frame = None

    def frame(self):
        if self._frame is None:
            self._frame, _ = group_test_drugs(self.parts[0], self.parts[2], self.fingerprints, self.sizes)
        return self._frame

    def load_targets(self):
        if self.target_audit is not None:
            return
        locked_files = read(P8)['mechanism_files']
        target_root = Path(locked_files[0]['path']).parent
        channels, sources, _ = bio2rdf(target_root)
        if sources['files'] != locked_files:
            raise ValueError('Bio2RDF mechanism sources differ from the P8 archive')
        profiles = channels['bio2rdf_target']['profiles']
        train, _, test = self.parts
        train_ids = sorted(drug_ids(train))
        keys = set(train_ids)
        cold = drug_ids(test) - keys
        train_profiles = {d: profiles[d] for d in train_ids if profiles.get(d)}
        fitted = fit_target_transform(train_ids, train_profiles)
        vocabulary = fitted['vocabulary']
        # The frozen transform is applied only after the train vocabulary/IDF/SVD have been fitted.
        matrix = target_matrix(self.drugs, profiles, vocabulary)
        target = np.asarray(matrix.multiply(fitted['idf']).tocsr() @ fitted['components'].T, dtype=np.float32)
        raw = np.array([bool(profiles.get(drug)) for drug in self.drugs])
        usable = matrix.getnnz(axis=1) > 0
        norms = np.linalg.norm(target, axis=1, keepdims=True)
        usable &= (norms.ravel() > 1e-8)
        target *= np.where(usable[:, None], math.sqrt(WIDTH) / np.maximum(norms, 1e-8), 0.)
        self.true_target = torch.from_numpy(target).cuda()
        self.usable_target = torch.from_numpy(usable).cuda()
        index = {d: i for i, d in enumerate(self.drugs)}
        self.raw_target_by_drug = {d: bool(raw[i]) for d, i in index.items()}
        self.usable_target_by_drug = {d: bool(usable[i]) for d, i in index.items()}
        independently_fitted_terms = set().union(*(profiles.get(d, set()) for d in train_ids))
        if (set(vocabulary) != independently_fitted_terms or keys & cold or set(train_profiles) & cold
                or not np.isfinite(target).all() or np.any(target[~usable])):
            raise ValueError('Target fitting provenance or missing-value encoding is invalid')
        heldout_terms = set().union(*(profiles.get(d, set()) for d in cold)) - independently_fitted_terms
        if heldout_terms.intersection(vocabulary):
            raise ValueError('Cold-only target terms entered the fit')

        def coverage(drugs):
            i = [index[d] for d in sorted(drugs)]
            return dict(drugs=len(i), annotated=int(raw[i].sum()), usable=int(usable[i].sum()),
                        annotated_oov_or_null=int((raw[i] & ~usable[i]).sum()),
                        annotated_fraction=float(raw[i].mean()), usable_fraction=float(usable[i].mean()))
        self.target_transform = fitted
        self.target_audit = dict(source=sources, source_channel='bio2rdf_target',
                                 type='typed drug-protein target associations',
                                 fitted_using='unique outer train drug IDs; fixed IDF and uncentered SVD',
                                 fit_drug_ids=train_ids, fit_drugs_sha256=ids_hash(train_ids),
                                 fit_annotated_drugs=len(train_profiles), fit_cold_drug_overlap=0,
                                 heldout_only_targets=len(heldout_terms), heldout_only_targets_in_vocabulary=0,
                                 train_vocabulary_size=len(vocabulary), svd_dimension=WIDTH,
                                 vocabulary_sha256=ids_hash(vocabulary), idf_sha256=hash_array(fitted['idf']),
                                 svd_sha256=hash_array(fitted['components']), explained_variance=fitted['explained_variance'],
                                 coverage={**{name: coverage(drug_ids(r)) for name, r in zip(PARTITIONS, self.parts)},
                                           'test_cold': coverage(cold)},
                                 mask_definition='usable after train-vocabulary projection; raw coverage tracked separately',
                                 supervised_side_data='target annotations only; no DDI data or labels used for fitting')
        say('B12 target audit ' + json.dumps(dict(vocabulary=len(vocabulary), fit_cold_overlap=0,
            heldout_only_features=len(heldout_terms), coverage=self.target_audit['coverage']), allow_nan=False))


class AnchorRows(IndexedRows):
    def __init__(self, rows, collate, fragments=False):
        super().__init__(rows, collate)
        self.fragments = fragments

    def batch(self, index):
        indices = index.numpy()
        h_ids, t_ids = self.head[indices], self.tail[indices]
        h, t, cross = self.collate.indexed(h_ids, t_ids)
        for graph, ids in ((h, h_ids), (t, t_ids)):
            graph.drug_index = torch.from_numpy(ids)
            if self.fragments:
                graph.brics_nodes = graph.y.eq(1).nonzero().flatten()
        return h.pin_memory(), t.pin_memory(), cross.pin_memory(), torch.from_numpy(self.y[indices]).pin_memory()


def model_for(arm, seed, assets=None):
    set_seed(seed)
    model = AnchorHDN(arm, assets) if arm in B_ARMS else HDN_DDI(**MODEL_ARGS)
    return model.cuda()


def smoke_all(parts, assets, collate, digest):
    train, _, _ = parts
    assets.load_targets()
    # A sentinel cold-ID injection must fail before the fit touches the matrix.
    true_train = sorted(drug_ids(train))
    try:
        fit_target_transform(true_train, {'held-out-smoke-sentinel': {'cold-only-target'}})
    except ValueError as exc:
        if 'non-training drug' not in str(exc):
            raise
    else:
        raise AssertionError('Target fit accepted a held-out input')
    sample = train.sample(n=96, random_state=42)
    reference = model_for('c2', 42).eval()
    original = reference.state_dict()
    for arm in B_ARMS:
        model = model_for(arm, 42, assets).eval()
        for name, param in original.items():
            torch.testing.assert_close(param, model.state_dict()[name], rtol=0, atol=0)
        indexed = AnchorRows(sample, collate, fragments=arm == 'b11')
        offsets = torch.arange(len(sample))
        h, t, cross, y = (g.cuda() for g in indexed.batch(offsets))
        with torch.inference_mode():
            expected = reference.classify(h.clone(), t.clone(), cross.clone())
            actual = model.classify(h, t, cross)
            torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)
            initial_error = (actual - expected).abs().max().item()
        optimizer = make_optimizer(model, FAST_BUDGET, fast=True)
        model.train()
        evidence = []
        for amp in (False, True):
            h, t, cross, y = (g.cuda() for g in indexed.batch(offsets))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                scores, auxiliary = model.train_scores(h, t, cross)
                ce = F.cross_entropy(scores.float(), y)
                loss = ce + BIO_ALIGN*auxiliary[0]
            require_finite(scores, 'smoke logits')
            require_finite(loss, 'smoke loss')
            if scores.dtype != (torch.bfloat16 if amp else torch.float32):
                raise ValueError(f'Unexpected {arm} autocast score dtype')
            loss.backward()
            grads = [(name, param.grad) for name, param in model.named_parameters() if param.grad is not None]
            missing = [name for name, p in model.named_parameters() if p.grad is None and '.readout.' not in name]
            if missing:
                raise ValueError(f'{arm} missing gradients: {missing}')
            for name, grad in grads:
                require_finite(grad, f'{arm} {name} gradient')
            gates = [grad for name, grad in grads if name in ('chem_gate', 'brics_gate', 'bio_gate')]
            if any(grad.norm().item() == 0 for grad in gates) or not gates:
                raise ValueError(f'{arm} cannot learn its zero-initialized gates')
            optimizer.step()
            require_finite(torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()])),
                           f'{arm} parameters after smoke optimizer step')
            evidence.append(dict(amp=amp, dtype=str(scores.dtype), ce=ce.item(), alignment=auxiliary[0].item(),
                                 observed=int(auxiliary[1].item()), dropped=int(auxiliary[2].item()),
                                 finite_gradients=len(grads)))
        report = dict(arm=arm, seed=42, split_sha256=digest, passed=True, unchanged_core_parameters=BASELINE_PARAMS,
                      original_logits_max_abs_at_zero_gate=initial_error, precision=evidence,
                      parameters=sum(p.numel() for p in model.parameters()))
        if arm == 'b12':
            report.update(target_coverage=assets.target_audit['coverage'], non_training_fit_rejected=True,
                          fit_cold_drug_overlap=0, heldout_only_targets_in_vocabulary=0)
        folder = OUTPUT / arm / 'seed-42'
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / 'smoke.json').exists():
            write(folder / 'smoke.json', report)
        say('smoke ' + json.dumps(report, allow_nan=False))


def fit(arm, seed, model, train, warm, stats, out, compute, resume):
    rng = torch.Generator().manual_seed(seed)
    loader = train.loader(FAST_BUDGET['batch_size'], rng)
    warm_loader = warm.loader(FAST_BUDGET['evaluation_batch_size'])
    opt = make_optimizer(model, FAST_BUDGET, fast=True)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=FAST_BUDGET['lr_gamma'])
    first, best, best_val, stopped = race_c.restore_training(model, opt, scheduler, rng, out, resume)
    end = stopped or FAST_BUDGET['epochs']
    path = out / 'history.jsonl'
    with ThreadPoolExecutor(max_workers=2) as executor, path.open('a', encoding='utf-8') as handle:
        for epoch in range(first, end+1):
            started = perf_counter()
            lr = scheduler.get_last_lr()[0]
            if arm == 'c2':
                train_report = race_c.train_epoch(arm, model, loader, opt, stats, executor, train)
            else:
                train_report = anchor_train_epoch(model, train, loader, executor, opt)
            train_seconds = perf_counter() - started
            val, is_best = None, False
            if validation_due(epoch, True):
                ce, p, y, _ = run_batches(model, warm, warm_loader, executor)
                val = dict(loss=ce, **compute(p, y))
                if best_val is None or (val['F1'], -ce) > (best_val['F1'], -best_val['loss']):
                    is_best, best_val = True, val
                    best = dict(arm=arm, seed=seed, protocol='fast', epoch=epoch, class_ids=list(range(1, 87)),
                                model_args=MODEL_ARGS, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
                    atomic_checkpoint(out / 'best.pt', best)
                if epoch-best['epoch'] >= FAST_BUDGET['patience']:
                    stopped = epoch
            scheduler.step()
            record = dict(epoch=epoch, lr=lr, train_seconds=train_seconds, seconds=perf_counter()-started,
                          **train_report, validation=val, is_best=is_best, checkpoint_eligible=val is not None,
                          patience_trigger_epoch=stopped)
            atomic_checkpoint(out / 'last.pt', dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                              scheduler=scheduler.state_dict(), best=best, best_validation=best_val,
                              patience_trigger_epoch=stopped, record=record, sampler_rng=rng.get_state(),
                              cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
            history_line(handle, record)
            say(f"{arm} seed {seed} epoch {epoch}/{end} " + json.dumps(record, allow_nan=False))
            if stopped is not None:
                break
    history = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if [r['epoch'] for r in history] != list(range(1, (stopped or FAST_BUDGET['epochs'])+1)):
        raise ValueError('Journal must reach the declared limit or the early stop')
    chosen = max((r for r in history if r['validation']), key=lambda r: (r['validation']['F1'], -r['validation']['loss']))
    if chosen['epoch'] != best['epoch'] or chosen['validation'] != best_val:
        raise ValueError('Warm-validation checkpoint selection mismatch')
    model.load_state_dict(best['state_dict'], strict=True)
    return best['epoch'], best_val, stopped, history


def folder_for(arm, seed):
    roots = {'b11': OUTPUT, 'b12': OUTPUT, 'c2': C_OUTPUT, 'baseline': FAST_OUTPUT}
    return roots[arm] / arm / f'seed-{seed}'


def checked_anchor(seed, parts, split_audit, digest):
    folder = folder_for('baseline', seed)
    config, metrics = read(folder / 'config.json'), read(folder / 'metrics.json')
    if (config['seed'] != seed or config['split_sha256'] != digest or sha(folder / 'split.json') != digest
            or config['row_index_sha256'] != split_audit['row_index_sha256']
            or config['protocol'] != 'fast' or config['model_args'] != MODEL_ARGS or config['parameters'] != BASELINE_PARAMS
            or config['train_local_ops'] != 'disjoint graph union'
            or config['optimizer'] != 'torch.optim.Adam(fused=True)' or config['dtype'] != 'float32'
            or config['train_autocast'] != 'bfloat16'
            or any(config[k] != v for k, v in FAST_BUDGET.items())):
        raise ValueError(f'Fast anchor seed {seed} differs from the locked protocol')
    for name, frame in zip(PARTITIONS[1:], parts[1:]):
        with np.load(folder / f'{name}-scores.npz', allow_pickle=False) as file:
            np.testing.assert_array_equal(file['row'], frame.index)
            np.testing.assert_array_equal(file['y'], frame.Y)
    hashes = {name: sha(folder / name) for name in
              ('config.json', 'metrics.json', 'best.pt', 'test-scores.npz', 'validation-scores.npz', 'slice-metrics.json')}
    slices = read(folder / 'slice-metrics.json')
    if slices['archived_scores_sha256'] != hashes['test-scores.npz']:
        raise ValueError(f'Fast anchor {seed} sliced on a different score file')
    return dict(folder=str(folder), seed=seed, split_sha256=digest, files_sha256=hashes,
                test=metrics['test'], slices={key: row['arm'] for key, row in slices['slices'].items()})


def sliced_comparison(test, train, p, frame, anchor):
    observed = slice_score(p, test.Y.to_numpy(), frame, class_groups(train))
    baseline = anchor['slices']
    if any((item['rows'], item['classes']) != (baseline[key]['rows'], baseline[key]['classes'])
           for key, item in observed.items()):
        raise ValueError('Test or slice coverage differs from baseline_fast')
    return {key: dict(arm=item, baseline=baseline[key],
                      delta={m: item[m]-baseline[key][m] for m in SUMMARY_NAMES}) for key, item in observed.items()}


def missing_comparison(asset, test, p, anchor):
    from sklearn.metrics import average_precision_score
    from run_v2_existence_probes import distribution_metrics

    frame = asset.frame()
    annotated = frame.drug.map(asset.raw_target_by_drug).to_numpy(dtype=bool)
    usable = frame.drug.map(asset.usable_target_by_drug).to_numpy(dtype=bool)
    with np.load(Path(anchor['folder']) / 'test-scores.npz', allow_pickle=False) as file:
        np.testing.assert_array_equal(test.index, file['row'])
        np.testing.assert_array_equal(test.Y, file['y'])
        baseline = file['p']
    result = {}
    for group, group_mask in row_groups(frame).items():
        if group not in ('All', 'G1', 'G2', 'G3'):
            continue
        result[group] = {}
        for name, mask in [('annotated', annotated), ('missing', ~annotated), ('usable', usable), ('fallback', ~usable)]:
            selected = group_mask & mask
            y = test.Y.to_numpy()[selected]

            def calculate(probabilities):
                if not len(y):
                    return dict(rows=0, classes=0, cold_drugs=0, **dict.fromkeys(SUMMARY_NAMES))
                values = probabilities[selected]
                support, f1, recall = distribution_metrics(y, values.argmax(1))
                present = support > 0
                ap = average_precision_score(y[:, None] == np.flatnonzero(present), values[:, present], average='macro')
                return dict(rows=len(y), classes=int(present.sum()), cold_drugs=int(frame.drug[selected].nunique()),
                            F1=float(f1[present].mean()), AUPR=float(ap), macro_recall=float(recall[present].mean()))

            arm_item, base_item = calculate(p), calculate(baseline)
            result[group][name] = dict(arm=arm_item, baseline=base_item,
                                       delta={m: arm_item[m]-base_item[m] if len(y) else None for m in SUMMARY_NAMES})
    return dict(seed=anchor['seed'], source='same held-out cold-drug cohorts from typed target annotations',
                strata=dict(annotated='raw typed target present', missing='no raw typed target',
                            usable='nonzero train-only target projection', fallback='no usable projection'),
                test_score_sha256=anchor['files_sha256']['test-scores.npz'],
                coverage=asset.target_audit['coverage']['test_cold'], slices=result)


def c2_diagnosis(seed, test, collate, stats, anchor, p, reverse, frame, paired):
    out = C_OUTPUT / 'baseline' / f'seed-{seed}'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'c-diagnostics.json'
    baseline_checkpoint = Path(anchor['folder']) / 'best.pt'
    y = test.Y.to_numpy()
    if path.exists():
        reference = read(path)
        if reference['anchor']['files_sha256']['test-scores.npz'] != anchor['files_sha256']['test-scores.npz']:
            raise ValueError('Baseline collision cache refers to different forward scores')
        base_mech = reference['mechanisms']
    else:
        with np.load(Path(anchor['folder']) / 'test-scores.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(test.index, saved['row'])
            base_pred = saved['p'].argmax(1)
        model = model_for('c2', seed)
        checkpoint = torch.load(baseline_checkpoint, weights_only=True, map_location='cpu')
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        with ThreadPoolExecutor(max_workers=2) as executor:
            _, base_rev = race_c.evaluate_directions(model, IndexedRows(test, collate), executor, reverse_only=True)
        base_rev = race_c.reverse_artifact(out, test, base_rev)
        base_mech = race_c.direction_metrics(base_pred, base_rev, y, frame, stats)
        write(path, dict(arm='baseline_fast', seed=seed, anchor=anchor, mechanisms=base_mech,
                         forward_source='archived test-scores.npz', reverse_source='one reverse-only pass'))
    values = race_c.direction_metrics(p.argmax(1), reverse, y, frame, stats)
    keys = ('same_event_collision', 'deviates_accuracy', 'top1_error_per_row', 'top1_error_among_errors')
    result = {group: dict(arm=item, baseline=base_mech[group],
                          delta={key: item[key]-base_mech[group][key]
                                 if item[key] is not None and base_mech[group][key] is not None else None for key in keys})
              for group, item in values.items()}
    return dict(arm='c2', seed=seed, anchor=anchor, mechanisms=result, slices=paired)


def write_once(path, payload):
    if not path.exists():
        write(path, payload)


def run_arm(arm, seed, parts, assets, collate, compute, anchor, digest, split_bytes):
    train, warm, test = parts
    output = folder_for(arm, seed)
    output.mkdir(parents=True, exist_ok=True)
    if arm == 'b12':
        assets.load_targets()
    model = model_for(arm, seed, assets)
    stats = race_c.TrainStatistics(train) if arm == 'c2' else None
    names = ('models.py', 'layers.py', 'train_ddi86.py', 'pair_batch.py', 'run_v2_race_b.py',
             'run_v2_race_c.py', 'run_v2_existence_probes.py', 'p8_mechanism_sources.py')
    config = dict(arm=arm, seed=seed, protocol='fast', phase='4D', model_args=MODEL_ARGS, **FAST_BUDGET,
                  parameters=sum(p.numel() for p in model.parameters()), unchanged_core_parameters=BASELINE_PARAMS,
                  decoder_parameters=sum(p.numel() for m in (model.co_attention, model.KGE) for p in m.parameters()),
                  split_sha256=digest, baseline_fast=anchor, optimizer='torch.optim.Adam(fused=True)',
                  scheduler='ExponentialLR', dtype='float32', train_autocast='bfloat16', tf32=False,
                  validation_epochs=[e for e in range(1, FAST_BUDGET['epochs'] + 1) if validation_due(e, True)],
                  checkpoint_rule='warm-val Macro-F1 and smaller CE; immediate patience stop',
                  core_sha256=_project.core_hashes(),
                  implementation_sha256={name: sha(Path(__file__).with_name(name)) for name in (*names, Path(__file__).name)},
                  device=torch.cuda.get_device_name(), python=sys.executable, torch=str(torch.__version__),
                  pyg=torch_geometric.__version__)
    if arm in B_ARMS:
        config.update(morgan=assets.chemistry_lock, dropout=DROP, residual_gate_limit=GATE_LIMIT,
                      residual_gate_initial=0., encoder='original HDN_DDI_Block chain',
                      decoder='original signed CoAttention and full-rank RESCAL')
        if arm == 'b11':
            config['injection_blocks'] = [0, 1]
        else:
            config.update(injection_blocks=list(range(6)), target_audit=assets.target_audit,
                          modality_dropout=DROP, alignment_weight=BIO_ALIGN)
            if not (output / 'target-transform.npz').exists():
                fitted = assets.target_transform
                np.savez_compressed(output / 'target-transform.npz', vocabulary=np.asarray(fitted['vocabulary']),
                                    document_frequency=fitted['df'], idf=fitted['idf'], components=fitted['components'])
            write_once(output / 'target-audit.json', assets.target_audit)
    else:
        original = read(folder_for('c2', 42) / 'config.json')
        if original['objective_settings']['prior_tau'] != race_c.PRIOR_TAU:
            raise ValueError('C2 hyperparameter differs from seed 42')
        config.update(train_statistics=stats.meta, objective_settings=original['objective_settings'],
                      objective='C2 original role-effective coverage log prior, train only')
    path = output / 'config.json'
    resume = path.exists()
    split_file = output / 'split.json'
    if resume:
        existing = read(path)
        compatible = dict(config)
        last_path = output / 'last.pt'
        if last_path.exists():
            saved = torch.load(last_path, map_location='cpu', weights_only=True)
            if saved['record']['epoch'] == (saved['patience_trigger_epoch'] or FAST_BUDGET['epochs']):
                own = Path(__file__).name
                compatible['implementation_sha256'] = dict(config['implementation_sha256'])
                compatible['implementation_sha256'][own] = existing['implementation_sha256'][own]
            del saved
        if existing != compatible or split_file.read_bytes() != split_bytes:
            raise ValueError('Cannot resume under different training provenance')
    else:
        if not split_file.exists():
            with split_file.open('xb') as handle:
                handle.write(split_bytes)
        elif split_file.read_bytes() != split_bytes:
            raise ValueError('Invalid output split file')
        write(path, config)
    say(f'{arm} seed {seed} begin {config["parameters"]:,} params; split {digest}')
    if arm in B_ARMS:
        tr, va, te = (AnchorRows(r, collate, fragments=arm == 'b11') for r in parts)
    else:
        tr, va, te = race_c.TrainRows(train, collate), IndexedRows(warm, collate), IndexedRows(test, collate)
    best, val, stopped, history = fit(arm, seed, model, tr, va, stats, output, compute, resume)
    say(f'{arm} seed {seed} checkpoint {best}/{len(history)}, exporting')
    with ThreadPoolExecutor(max_workers=2) as executor:
        validation = run_batches(model, va, va.loader(512), executor, save_logits=True)
        if arm == 'c2':
            result, reverse = race_c.evaluate_directions(model, te, executor)
        else:
            result = run_batches(model, te, te.loader(512), executor, save_logits=True)
    _, vp, vy = write_scores(output, 'validation', warm, validation)
    test_loss, p, y = write_scores(output, 'test', test, result)
    np.testing.assert_allclose(compute(vp, vy)['F1'], val['F1'], atol=1e-4, rtol=0)
    test_metrics = dict(loss=test_loss, **compute(p, y))
    frame = assets.frame()
    sliced = sliced_comparison(test, train, p, frame, anchor)
    np.testing.assert_allclose([test_metrics['F1'], test_metrics['AUPR']],
                               [sliced['All']['arm'][key] for key in ('F1', 'AUPR')], atol=1e-12, rtol=0)
    slices = dict(arm=arm, seed=seed, reference='baseline_fast', protocol='fast', slices=sliced,
                  archived_metrics=anchor['test'], archived_scores_sha256=anchor['files_sha256']['test-scores.npz'])
    write_once(output / 'slice-metrics.json', slices)
    if arm == 'b11':
        write_once(output / 'readout-check.json', dict(blocks=[0, 1],
                   chem_gate=(GATE_LIMIT*model.chem_gate.detach().tanh()).cpu().tolist(),
                   brics_gate=(GATE_LIMIT*model.brics_gate.detach().tanh()).cpu().tolist()))
    if arm == 'b12':
        write_once(output / 'missing-target-slices.json', missing_comparison(assets, test, p, anchor))
        write_once(output / 'readout-check.json', dict(blocks=list(range(6)),
                   bio_gate=(GATE_LIMIT*model.bio_gate.detach().tanh()).cpu().tolist(),
                   last_epoch_alignment=history[-1]['weighted_alignment'],
                   last_epoch_modal_dropout_fraction=history[-1]['modal_dropout_fraction']))
    if arm == 'c2':
        reverse = race_c.reverse_artifact(output, test, reverse)
        write_once(output / 'c-diagnostics.json', c2_diagnosis(seed, test, collate, stats, anchor, p, reverse, frame, sliced))
    metrics = dict(arm=arm, seed=seed, phase='4D', protocol='fast', best_epoch=best, validation=val,
                   test=test_metrics, actual_epochs=len(history), patience_trigger_epoch=stopped,
                   evaluated_rows=dict(validation=len(vy), test=len(y)),
                   train_compute_seconds=sum(row['seconds'] for row in history), export_source_sha256=sha(Path(__file__)))
    write(output / 'metrics.json', metrics)
    say(f'{arm} seed {seed} complete ' + json.dumps(dict(**metrics, delta=sliced['All']['delta'],
        g3_delta=sliced['G3']['delta'], tail_delta=sliced['Tail']['delta']), allow_nan=False))


def b_report():
    paths = {arm: folder_for(arm, 42) for arm in B_ARMS}
    if any(not (folder / 'metrics.json').exists() for folder in paths.values()):
        return
    models = {arm: dict(metrics=read(folder / 'metrics.json'), slices=read(folder / 'slice-metrics.json')['slices'],
                        readout=read(folder / 'readout-check.json'), parameters=read(folder / 'config.json')['parameters'])
              for arm, folder in paths.items()}
    b12 = paths['b12']
    missing = read(b12 / 'missing-target-slices.json')
    audit = read(b12 / 'target-audit.json')
    lines = ['# 阶段 4D · HDN 虚拟分子节点读出', '',
             'seed 42。比较同一批外层冷启动测试行。原版六层主干、带符号 CoAttention 和全秩 RESCAL 均保留。',
             'Δ 单位为百分点，均相对于同种子 baseline_fast。', '',
             '## 全量结果', '']
    base = models['b11']['slices']['All']['baseline']
    rows = [('baseline_fast', f'{BASELINE_PARAMS:,}', '30 / 30',
             *(race_c.rate(base[key]) for key in SUMMARY_NAMES), '—', '—', '—')]
    for arm, entry in models.items():
        point = entry['slices']['All']
        m = entry['metrics']
        rows.append((arm.upper(), f"{entry['parameters']:,}", f"{m['best_epoch']} / {m['actual_epochs']}",
                     *(race_c.rate(point['arm'][key]) for key in SUMMARY_NAMES),
                     *(race_c.rate(point['delta'][key], True) for key in SUMMARY_NAMES)))
    race_c.table(lines, ['模型', '参数', '最佳轮 / 实跑轮', 'F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall'], rows)
    lines.extend(['', '## 九个切片', ''])
    race_c.table(lines, ['模型', '切片', '行数', 'F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall'],
                 [(arm.upper(), group, item['arm']['rows'], *(race_c.rate(item['arm'][key]) for key in SUMMARY_NAMES),
                   *(race_c.rate(item['delta'][key], True) for key in SUMMARY_NAMES))
                  for arm, model in models.items() for group, item in model['slices'].items()])
    coverage = audit['coverage']['test_cold']
    lines.extend(['', '## B12 靶点缺失复诊', '',
                  f"测试冷药 {coverage['drugs']} 种，有原始靶点 {coverage['annotated']} 种、"
                  f"可用训练投影 {coverage['usable']} 种。仅外层 train 构建 {audit['train_vocabulary_size']:,} 个靶点的词表、"
                  'IDF 和 SVD。可用与回退按投影分组，有注释与缺失按原始注释分组。', ''])
    race_c.table(lines, ['组', '靶点状态', '冷药', '行数', 'F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall'],
                 [(group, state, it['arm']['cold_drugs'], it['arm']['rows'],
                   *(race_c.rate(it['arm'][key]) for key in SUMMARY_NAMES),
                   *(race_c.rate(it['delta'][key], True) for key in SUMMARY_NAMES))
                  for group, members in missing['slices'].items() for state, it in members.items()])
    finish_reports(OUTPUT, 'leaderboard', lines, dict(seed=42, protocol='fast', reference='baseline_fast', arms=models,
                  missing_target_slices=missing, target_audit=audit))


def finish_reports(folder, name, lines, payload):
    write_once(folder / f'{name}.json', payload)
    path = folder / f'{name}.md'
    if not path.exists():
        with path.open('x', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')
    say(f'Completed report {path}')


def c_report():
    if any(not (folder_for('c2', s) / 'metrics.json').is_file() for s in SEEDS):
        return
    per_seed = {}
    for seed in SEEDS:
        c = folder_for('c2', seed)
        b = folder_for('baseline', seed)
        sliced = read(c / 'slice-metrics.json')
        split_files = c / 'split.json', b / 'split.json'
        if (split_files[0].read_bytes() != split_files[1].read_bytes()
                or sliced['archived_scores_sha256'] != sha(b / 'test-scores.npz')):
            raise ValueError(f'Seed {seed} results are not paired')
        per_seed[str(seed)] = dict(metrics=read(c / 'metrics.json'), baseline_metrics=read(b / 'metrics.json'),
                                  split_sha256=sha(split_files[0]), slices=sliced['slices'])
    stats = {}
    for group in race_c.SLICES:
        stats[group] = {}
        for arm in ('baseline', 'arm', 'delta'):
            stats[group][arm] = {}
            for metric in SUMMARY_NAMES:
                x = [p['slices'][group][arm][metric] for p in per_seed.values()]
                stats[group][arm][metric] = dict(mean=float(np.mean(x)), std=float(np.std(x, ddof=1)))
    lines = ['# 阶段 4D · C2 三种子正式配对', '',
             '每个种子使用自己的归档单冷切分和 fast 基线。Δ 按种子内相同测试行计算。'
             '标准差为三个种子的样本标准差。', '', '## 全量逐种子', '']
    pairs = []
    for seed, data in per_seed.items():
        a = data['slices']['All']
        pairs.append((seed, *(race_c.rate(a['baseline'][k]) for k in SUMMARY_NAMES),
                      *(race_c.rate(a['arm'][k]) for k in SUMMARY_NAMES),
                      *(race_c.rate(a['delta'][k], True) for k in SUMMARY_NAMES)))
    race_c.table(lines, ['Seed', '基线 F1', '基线 AP', '基线 Recall', 'C2 F1', 'C2 AP', 'C2 Recall',
                         'ΔF1 pp', 'ΔAP pp', 'ΔRecall pp'], pairs)
    lines.extend(['', '## 三种子切片均值 ± 标准差', ''])
    race_c.table(lines, ['切片', '基线 F1', '基线 AP', '基线 Recall', 'C2 F1', 'C2 AP', 'C2 Recall',
                         'ΔF1 pp', 'ΔAP pp', 'ΔRecall pp'],
                 [(group, *(f"{race_c.rate(overview[a][m]['mean'], a=='delta')} ± {race_c.rate(overview[a][m]['std'])}"
                            for a in ('baseline', 'arm', 'delta') for m in SUMMARY_NAMES))
                  for group, overview in stats.items()])
    finish_reports(C_OUTPUT, 'c2_three_seed_summary', lines,
                   dict(seeds=SEEDS, protocol='fast', per_seed=per_seed, paired=stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke-all', action='store_true')
    mode.add_argument('--run-all', action='store_true')
    mode.add_argument('--arm', choices=(*B_ARMS, 'baseline', 'c2'))
    parser.add_argument('--seed', type=int, choices=SEEDS, default=42)
    parser.add_argument('--protocol', choices=('fast',), default='fast')
    args = parser.parse_args()
    if (args.smoke_all or args.run_all or args.arm == 'b11') and args.seed != 42:
        parser.error('The joint pilot and B11 are locked to seed 42')
    if args.arm in ('baseline', 'c2') and args.seed == 42:
        parser.error('The seed-42 baseline and C2 are already archived')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error('4D requires native CUDA BF16')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with threadpool_limits(limits=4):
        rows, collate, split_fn, compute = data()
        pair = (('b11',42), ('b12',42), ('baseline',1002), ('baseline',1005), ('c2',1002), ('c2',1005))
        jobs = pair if args.run_all else ((args.arm, args.seed),)
        seeds = {seed for _, seed in jobs}
        splits = {s: locked_split(rows, split_fn, s) for s in sorted(seeds)}
        if any(locked[4] != read(ARCHIVE / 'protocol.json')['split_audit_sha256'][str(seed)]
               for seed, locked in splits.items()):
            raise ValueError('Frozen split digest differs from the three-seed protocol')
        if args.smoke_all:
            parts, _, _, _, digest = splits[42]
            smoke_all(parts, Assets(parts, collate), collate, digest)
            return
        assets = {}
        for arm, seed in jobs:
            out = folder_for(arm, seed)
            if (out / 'metrics.json').exists():
                continue
            if arm == 'baseline':
                # The historical CLI is seed-42-only in fast mode. Its seed-aware
                # training function is reused directly without changing that file.
                race_b.run('baseline', seed, rows, collate, split_fn, compute,
                           resume=(out / 'config.json').exists(), protocol='fast')
                continue
            parts, audit, _, split_bytes, digest = splits[seed]
            anchor = checked_anchor(seed, parts, audit, digest)
            if seed not in assets:
                assets.clear()
                assets[seed] = Assets(parts, collate)
            run_arm(arm, seed, parts, assets[seed], collate, compute, anchor, digest, split_bytes)
            if arm == 'b12':
                b_report()
        b_report()
        c_report()


if __name__ == '__main__':
    main()

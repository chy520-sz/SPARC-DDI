"""Train inner B12 checkpoints and lock the Stage 6 semi-parametric combination."""

import argparse
import hashlib
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs
from scipy.special import softmax
from sklearn.metrics import average_precision_score, f1_score, recall_score
from threadpoolctl import threadpool_limits

import run_v2_race_b_v3 as b12
import run_v2_stage5a_summary as stage5a
import run_v2_stage5d_summary as stage5d
from audit_cross_model_chemical import chemistry, drug_ids
from audit_p83_label_transfer import partner_index
from p10_neighbor_votes import top_weights
from p8_mechanism_sources import bio2rdf
from run_v2_existence_probes import data, read, row_groups, sha
from run_v2_race_b import FAST_BUDGET, FAST_OUTPUT, SUMMARY_NAMES, locked_split, run_batches, say, slice_score
from run_v2_race_c import SLICES
from run_v2_race_c_v2 import exact_macro, show, store_npz
from run_v2_race_c_v3 import save_json
from train_inner_coldval_backbones import hash_index, make_inner_split


OUTPUT = FAST_OUTPUT.with_name('stage6_unified_ours')
SEEDS = (42, 1002, 1005)
CLASSES = 86
EVENTS = np.arange(CLASSES)
MODELS = ('Baseline', 'A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC-fixed', 'Unified-Ours')
SINGLES = ('A', 'B', 'C')
DOUBLES = ('AB', 'AC', 'BC')
P_C13 = (1.5, .01, .50)  # alpha, epsilon, beta
FIXED = {42: .55, 1002: .75, 1005: .60}
GATE_GRID = (0., .10, .20, .30, .40, .55, .70, .85)
GATE_THRESHOLDS = (.40, .60)
PRIOR_GRID = ((0., .01, 0.), P_C13, *product((.5, 1., 1.5), (.01, .1, .5), (0., .5)))
RULE = 'Maximize equal-weight inner cold Macro-F1 and Macro-AP, ties keep the first rule'


def locked_inner(seed, outer):
    train, warm, test = outer[0]
    fit, monitor, valid, audit = make_inner_split(train, warm, test, seed)
    ce_dir = stage5a.inner_ce_root(seed)
    source = ce_dir/'inner-split.json'
    raw = source.read_bytes()
    recorded = json.loads(raw)
    if (recorded.pop('outer_split_lock')['sha256'] != outer[4] or recorded != audit
            or read(ce_dir/'training-loss.json')['name'] != 'ce'):
        raise ValueError(f'Inner CE archive mismatch for seed {seed}')
    ids_fit, ids_monitor = drug_ids(fit), drug_ids(monitor)
    cold_inner = set(audit['inner_cold_drugs'])
    cold_external = drug_ids(test) - drug_ids(train)
    indices = [set(p.index) for p in (fit, monitor, valid, test)]
    if ((ids_fit | ids_monitor) & cold_inner or (drug_ids(valid) | ids_fit | ids_monitor) & cold_external
            or not set(valid.index).issubset(train.index)
            or any(left & right for i, left in enumerate(indices) for right in indices[i+1:])):
        raise ValueError('Cold rows or drugs entered an inner fit or monitor set')
    # Exact archived bytes are used for the local lock after reconstructing every split field.
    return (fit, monitor, valid), raw, dict(path=str(source), sha256=hashlib.sha256(raw).hexdigest(),
                                           inner_cold_ids=sorted(cold_inner), outer_cold_ids=sorted(cold_external),
                                           fit_row_sha256=hash_index(fit), monitor_row_sha256=hash_index(monitor),
                                           cold_row_sha256=hash_index(valid))


def restricted_assets(parts, collate, lock):
    allowed = set.union(*(drug_ids(frame) for frame in parts))
    selected = {d: i for d, i in collate.drug_indices.items() if d in allowed}
    if set(selected) != allowed or allowed.intersection(lock['outer_cold_ids']):
        raise ValueError('Projection inputs include an outer-cold drug or lack an inner drug')
    assets = b12.Assets(parts, SimpleNamespace(drug_indices=selected))
    assets.load_targets()
    current = assets.target_audit
    fit = set(current['fit_drug_ids'])
    overlaps = (fit.intersection(lock['inner_cold_ids']), fit.intersection(lock['outer_cold_ids']))
    if any(overlaps) or fit != drug_ids(parts[0]):
        raise ValueError('Inner target vocabulary/IDF/SVD contains held-out drugs')
    current.update(fitted_using='unique inner_train drug IDs; fixed IDF and uncentered SVD',
                   fit_inner_cold_overlap=0, fit_outer_cold_overlap=0, projected_outer_cold_drugs=0,
                   projected_drugs=len(allowed), inner_split_sha256=lock['sha256'],
                   fit_row_sha256=lock['fit_row_sha256'])
    # AnchorRows retains the original collator indices. Inaccessible slots stay zero.
    indices = torch.tensor(list(selected.values()), dtype=torch.long, device='cuda')
    for name in ('morgan', 'true_target', 'usable_target'):
        tensor = getattr(assets, name)
        expanded = tensor.new_zeros((len(collate.drug_indices), *tensor.shape[1:]))
        expanded.index_copy_(0, indices, tensor)
        setattr(assets, name, expanded)
    return assets


def observed_metrics(p, y):
    present = np.unique(y)
    return dict(F1=float(f1_score(y, p.argmax(1), labels=present, average='macro', zero_division=0)),
                AUPR=float(average_precision_score(y[:, None] == present, p[:, present], average='macro')))


def inner_warm_metrics(p, y):
    # The outer B12 rule averages F1 over all 86 event IDs. Handle an absent class
    # in inner warm-val without changing the F1 comparison or CE tie-break.
    scores = observed_metrics(p, y)
    return {key: value * len(np.unique(y))/CLASSES for key, value in scores.items()}


def train_inner(seed, inner, collate):
    parts, raw, lock = inner
    fit, monitor, valid = parts
    out = OUTPUT/'inner-b12'/f'seed-{seed}'
    out.mkdir(parents=True, exist_ok=True)
    split_file = out/'inner-split.json'
    if not split_file.exists():
        with split_file.open('xb') as handle:
            handle.write(raw)
    if sha(split_file) != lock['sha256']:
        raise ValueError('Inner split copy diverged from the exact CE archive')
    scores_path = out/'inner-b12-cold-val-scores.npz'
    if (out/'metrics.json').exists():
        done = read(out/'metrics.json')
        if (done['split_sha256'] != lock['sha256'] or done['scores_sha256'] != sha(scores_path)
                or done['checkpoint_sha256'] != sha(out/'best.pt')):
            raise ValueError('Archived inner B12 artifacts changed')
        return
    assets = restricted_assets(parts, collate, lock)
    model = b12.model_for('b12', seed, assets)
    names = ('models.py', 'layers.py', 'pair_batch.py', 'run_v2_race_b.py', 'run_v2_race_b_v3.py',
             'p8_mechanism_sources.py', 'train_inner_coldval_backbones.py')
    config = dict(seed=seed, arm='inner-b12', protocol='fast', **FAST_BUDGET, lock=lock,
                  source_sha256={name: sha(Path(__file__).with_name(name)) for name in names},
                  inner_training_sha256=hashlib.sha256(''.join(inspect.getsource(fn) for fn in (
                      locked_inner, restricted_assets, train_inner, inner_warm_metrics, observed_metrics)).encode()).hexdigest(),
                  model_args=b12.MODEL_ARGS, parameters=sum(p.numel() for p in model.parameters()),
                  optimizer='Adam fused', checkpoint_rule='inner warm-val Macro-F1, ties by CE',
                  alignment_weight=b12.BIO_ALIGN, modality_dropout=b12.DROP,
                  train_autocast='bfloat16', evaluation_dtype='float32', tf32=False,
                  target_vocabulary_sha256=assets.target_audit['vocabulary_sha256'],
                  target_idf_sha256=assets.target_audit['idf_sha256'], target_svd_sha256=assets.target_audit['svd_sha256'])
    outer_config = read(b12.folder_for('b12',seed)/'config.json')
    np.testing.assert_equal(config['parameters'], outer_config['parameters'])
    if any(outer_config[k] != config[k] for k in (*FAST_BUDGET, 'model_args', 'modality_dropout', 'alignment_weight')):
        raise ValueError('Inner B12 budget differs from the archived outer B12')
    resume = (out/'config.json').exists()
    save_json(out/'config.json', config, identical=True)
    save_json(out/'target-audit.json', assets.target_audit, identical=True)
    target = assets.target_transform
    store_npz(out/'target-transform.npz', vocabulary=np.array(target['vocabulary']), idf=target['idf'],
              document_frequency=target['df'], components=target['components'])
    tr, va, cold = (b12.AnchorRows(r, collate) for r in parts)
    say(f'Inner B12 seed {seed} start {len(fit)} fit / {len(monitor)} warm / {len(valid)} cold rows')
    best, chosen, stopped, timeline = b12.fit('b12', seed, model, tr, va, None, out, inner_warm_metrics, resume)
    with ThreadPoolExecutor(max_workers=2) as executor:
        _, p, y, z = run_batches(model, cold, cold.loader(FAST_BUDGET['evaluation_batch_size']),
                                 executor, save_logits=True)
    if z.dtype != np.float32 or p.dtype != np.float32:
        raise ValueError('Inner-cold B12 export must be FP32')
    checkpoint = sha(out/'best.pt')
    store_npz(scores_path, row=valid.index.to_numpy(), y=y, p=p, logits=z, checkpoint_sha256=checkpoint,
              split_sha256=lock['sha256'])
    with np.load(scores_path, allow_pickle=False) as scores:
        for key, value in [('row', valid.index), ('y', y), ('checkpoint_sha256', checkpoint)]:
            np.testing.assert_array_equal(scores[key], value)
        np.testing.assert_allclose(scores['p'], p, rtol=1e-5, atol=2e-6)
    done = dict(seed=seed, best_epoch=best, actual_epochs=len(timeline), patience_trigger_epoch=stopped,
                inner_warm=chosen, inner_cold=observed_metrics(p,y), inner_train_rows=len(fit),
                split_sha256=lock['sha256'], scores_sha256=sha(scores_path), checkpoint_sha256=checkpoint,
                train_validation_seconds=sum(r['seconds'] for r in timeline))
    save_json(out/'metrics.json', done)
    say(f'Inner B12 seed {seed} complete ' + json.dumps(done, allow_nan=False))


def setup_cuda():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('Inner B12 requires native BF16 CUDA')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def training_main(seed=None):
    setup_cuda()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        rows, collate, split, _ = data()
        for current in (SEEDS if seed is None else (seed,)):
            train_inner(current, locked_inner(current, locked_split(rows, split, current)), collate)


def directed_votes(train, query, fingerprints):
    known = sorted(drug_ids(train))
    h = query.ID1.isin(known).to_numpy()
    t = query.ID2.isin(known).to_numpy()
    if not np.all(h ^ t) or not train.index.intersection(query.index).empty:
        raise ValueError('Same-partner retrieval requires disjoint single-cold queries')
    frame = pd.DataFrame(dict(drug=np.where(h, query.ID2, query.ID1),
                              partner=np.where(h, query.ID1, query.ID2),
                              cold_role=np.where(h, 'tail', 'head')))
    cold = sorted(frame.drug.unique())
    bank = [fingerprints[d] for d in known]
    similarity = np.asarray([DataStructs.BulkTanimotoSimilarity(fingerprints[d], bank) for d in cold])
    rows = frame.drug.map({d: i for i, d in enumerate(cold)}).to_numpy()
    index = partner_index(train, known)
    result = np.zeros((len(query), CLASSES), dtype=np.float64)
    maximum = np.zeros(len(query), dtype=np.float64)
    for key, offsets in frame.groupby(['partner', 'cold_role'], sort=False).indices.items():
        if key not in index:
            continue
        references, probabilities = index[key]
        relevant = similarity[np.ix_(rows[offsets], references)]
        maximum[offsets] = relevant.max(1)
        result[offsets] = top_weights(relevant) @ probabilities
    mask = maximum > 0
    if np.any((maximum < 0) | (maximum > 1)):
        raise ValueError('Invalid Tanimoto similarity')
    np.testing.assert_allclose(result.sum(1), mask, atol=1e-12, rtol=0)
    return result, mask, maximum


def role_probability(base, counts, params):
    update = stage5d.shift(counts, *params)
    active = np.ptp(update, axis=1) > 0
    calibrated = base.astype(np.float64, copy=True)
    calibrated[active] = softmax(np.log(np.maximum(calibrated[active], np.finfo(float).tiny)) + update[active], axis=1)
    return calibrated


def adaptive_fuse(base, votes, active, maximum, weights):
    weights = np.asarray(weights, dtype=np.float64)
    if (weights.shape != (3,) or np.any(np.diff(weights) < 0) or weights[0] < 0 or weights[-1] > 1):
        raise ValueError('Expected monotone G3, G2, G1 retrieval weights')
    band = np.searchsorted(GATE_THRESHOLDS, maximum, side='right')
    per_row = np.where(active, weights[band], 0.)
    return stage5a.fuse(base, votes, active, per_row[active, None]), per_row


def calibrate(seed, inner, fingerprints):
    (fit, _, valid), _, lock = inner
    out = OUTPUT/'inner-b12'/f'seed-{seed}'
    path = out/'inner-b12-cold-val-scores.npz'
    metrics = read(out/'metrics.json')
    source = dict(inner_split_sha256=lock['sha256'], checkpoint_sha256=sha(out/'best.pt'),
                  inner_scores_sha256=sha(path), target_audit_sha256=sha(out/'target-audit.json'),
                  script_sha256=sha(Path(__file__)), fit_row_sha256=hash_index(fit))
    if (source['inner_split_sha256'] != metrics['split_sha256']
            or source['inner_scores_sha256'] != metrics['scores_sha256']
            or source['checkpoint_sha256'] != metrics['checkpoint_sha256']):
        raise ValueError('Calibration does not match the completed inner B12')
    lock_path = out/'calibration.json'
    if lock_path.exists():
        frozen = read(lock_path)
        if frozen['source'] != source:
            raise ValueError('Calibration artifact belongs to a different inner B12')
        return frozen
    with np.load(path, allow_pickle=False) as scores:
        np.testing.assert_array_equal(scores['row'], valid.index)
        np.testing.assert_array_equal(scores['y'], valid.Y)
        if str(scores['checkpoint_sha256']) != source['checkpoint_sha256'] or str(scores['split_sha256']) != lock['sha256']:
            raise ValueError('Inner logits use another checkpoint or split')
        p = scores['p']
    eligible = valid.ID1.isin(drug_ids(fit)) ^ valid.ID2.isin(drug_ids(fit))
    cold = valid.loc[eligible]
    p = p[eligible.to_numpy()]
    y = cold.Y.to_numpy()
    counts = stage5d.known_partner_counts(fit, cold)
    votes, active, maximum = directed_votes(fit, cold, fingerprints)
    support = np.bincount(y, minlength=CLASSES)
    groups = [(c, np.flatnonzero(y == c)) for c in np.flatnonzero(support)]

    def evaluate(probabilities):
        f1, ap = exact_macro(probabilities, y, groups, support)
        return dict(F1=f1, AUPR=ap, objective=(f1+ap)/2)

    prior_trials = [dict(prior=list(setting), **evaluate(role_probability(p, counts, setting)))
                    for setting in dict.fromkeys(PRIOR_GRID)]
    fitted = max(prior_trials, key=lambda r: r['objective'])
    # Compare the frozen Stage 5D C13 prior against the best recalibrated inner B12 prior.
    grid = []
    for prior in dict.fromkeys((P_C13, tuple(fitted['prior']))):
        adjusted = role_probability(p, counts, prior)
        for rule in combinations_with_replacement(GATE_GRID, 3):
            mixed, _ = adaptive_fuse(adjusted, votes, active, maximum, rule)
            grid.append(dict(prior=list(prior), retrieval_weights_G3_G2_G1=list(rule), **evaluate(mixed)))
    best = max(grid, key=lambda r: r['objective'])
    prior_fixed = role_probability(p, counts, P_C13)
    original_fixed = evaluate(stage5a.fuse(prior_fixed, votes, active, FIXED[seed]))
    band = np.searchsorted(GATE_THRESHOLDS, maximum, side='right')
    info = dict(seed=seed, source=source, selected=best, prior_trials=prior_trials,
                gate_trials=grid, rule=RULE, eligible_cold_rows=len(cold),
                calibration_rows_sha256=hash_index(cold), omitted_unseen_partner_rows=int((~eligible).sum()),
                eligible_cold_drugs=len(drug_ids(cold)-drug_ids(fit)),
                fit_drugs=len(drug_ids(fit)), observed_classes=int(np.count_nonzero(support)),
                outer_test_used_for_selection=False, retrieval_active_rows=int(active.sum()),
                active_rows_by_similarity_band=np.bincount(band[active], minlength=3).tolist(),
                threshold_order=['G3', 'G2', 'G1'], thresholds=list(GATE_THRESHOLDS),
                gate_similarity='maximum positive Tanimoto among same-partner same-role training references',
                uncalibrated_inner=evaluate(p), fixed_prelim_inner=original_fixed)
    save_json(lock_path, info, identical=True)
    say(f'Inner gate seed {seed} locked ' + json.dumps(best, allow_nan=False))
    return info


def raw_targets():
    files = read(b12.P8)['mechanism_files']
    channels, source, _ = bio2rdf(Path(files[0]['path']).parent)
    if source['files'] != files:
        raise ValueError('Outer target annotation source has changed')
    return channels['bio2rdf_target']['profiles'], source


def metrics_direct(p, y):
    result = observed_metrics(p, y)
    result['macro_recall'] = float(recall_score(y, p.argmax(1), labels=np.unique(y),
                                               average='macro', zero_division=0))
    return result


def missing_targets(test, ref, scores, targets, original_check):
    frame = ref['frame']
    observed = frame.drug.map(lambda d: bool(targets.get(d))).to_numpy()
    groups = row_groups(frame)
    result = {}
    for g in ('All', 'G1', 'G2', 'G3'):
        result[g] = {}
        for coverage, flag in [('annotated', observed), ('missing', ~observed)]:
            mask = groups[g] & flag
            y = test.Y.to_numpy()[mask]
            if len(y) != original_check['slices'][g][coverage]['arm']['rows']:
                raise ValueError('Target stratification does not match the archived B12 audit')
            arm = metrics_direct(scores[mask], y) if len(y) else dict.fromkeys(SUMMARY_NAMES)
            base = metrics_direct(ref['parent']['Baseline'][mask], y) if len(y) else dict.fromkeys(SUMMARY_NAMES)
            result[g][coverage] = dict(rows=len(y), cold_drugs=int(frame.drug[mask].nunique()),
                                       classes=int(np.unique(y).size), arm=arm, baseline=base,
                                       delta={m: arm[m]-base[m] if len(y) else None for m in SUMMARY_NAMES})
    return result


def score_seed(seed, outer, reference, fingerprints, calibration, targets=None):
    train, _, test = outer[0]
    baseline, a, b, ab = (reference['parent'][k] for k in stage5d.PARENTS)
    rebuilt_votes, active, maximum = directed_votes(train, test, fingerprints)
    np.testing.assert_array_equal(active, reference['active'])
    # BLAS thread counts can change the last bit of a vote. Use the archived
    # mass after verifying that the directed references reproduce it.
    np.testing.assert_allclose(rebuilt_votes, reference['votes'], atol=1e-15, rtol=0)
    votes = reference['votes']
    if reference['weight'] != FIXED[seed]:
        raise ValueError('Fixed combination weight differs from the accepted Stage 5A lock')
    archive = stage5d.OUTPUT/'c13'/f'seed-{seed}'
    prior = read(archive/'metrics.json')['chosen']
    if (prior['alpha'], prior['epsilon'], prior['beta']) != P_C13:
        raise ValueError('Archived C13 differs from the fixed Stage 5D prior')
    counts = stage5d.known_partner_counts(train, test)
    c, bc = (role_probability(prob, counts, P_C13) for prob in (baseline, b))
    np.testing.assert_array_equal(c, stage5a.load_scores(archive/'parent-0-test-scores.npz', test))
    np.testing.assert_array_equal(bc, stage5a.load_scores(archive/'parent-2-test-scores.npz', test))
    ac = stage5a.fuse(c, votes, active, FIXED[seed])
    fixed = stage5a.fuse(bc, votes, active, FIXED[seed])
    probs = dict(zip(MODELS, (baseline, a, b, c, ab, ac, bc, fixed)))
    per_row = None
    if calibration is not None:
        locked = calibration['selected']
        parametric = role_probability(b, counts, locked['prior'])
        probs['Unified-Ours'], per_row = adaptive_fuse(parametric, votes, active, maximum,
                                                      locked['retrieval_weights_G3_G2_G1'])
        np.testing.assert_array_equal(per_row[~active], np.zeros((~active).sum()))
        np.testing.assert_array_equal(probs['Unified-Ours'][~active], parametric[~active])
    y = test.Y.to_numpy()
    measured = {arm: slice_score(p, y, reference['frame'], reference['classes']) for arm, p in probs.items()}
    if calibration is None:
        return measured
    exports = {}
    for arm, p in probs.items():
        out = OUTPUT/'scores'/arm/f'seed-{seed}'/'test-scores.npz'
        fields = dict(row=test.index.to_numpy(), y=y, p=p, split_sha256=outer[4])
        if arm == 'Unified-Ours':
            fields.update(same_partner_smax=maximum, gate_weight=per_row, usable_retrieval=active)
        store_npz(out, **fields)
        saved = stage5a.load_scores(out, test)
        np.testing.assert_array_equal(saved, p)
        independent = metrics_direct(saved, y)
        error = max(abs(independent[m]-measured[arm]['All'][m]) for m in SUMMARY_NAMES)
        if error != 0.:
            raise ValueError(f'Independent recompute failed for {arm} seed-{seed}: {error}')
        with np.load(out, allow_pickle=False) as check:
            if str(check['split_sha256']) != outer[4]:
                raise ValueError('Export has a different split hash')
        exports[arm] = dict(path=str(out), sha256=sha(out), independent_metric_max_abs_error=error)
    missing = missing_targets(test, reference, probs['Unified-Ours'], targets,
                             read(b12.folder_for('b12',seed)/'missing-target-slices.json'))
    corrections = {name: stage5d.corrections(test, baseline, probs[name]) for name in (*SINGLES, 'Unified-Ours')}
    bins = np.searchsorted(GATE_THRESHOLDS, maximum, side='right')
    gate = dict(active_rows=int(active.sum()), rows=len(y), mean_weight=float(per_row.mean()),
                active_rows_by_band=np.bincount(bins[active], minlength=3).tolist(),
                active_mean_smax=float(maximum[active].mean()), zero_weight_rows=int((per_row == 0).sum()))
    return dict(seed=seed, split_sha256=outer[4], scores=exports, models=measured, missing=missing,
                gate=gate, corrections=corrections, source_scores=reference['sources'])


def compare_models(models):
    paired = {arm: stage5d.paired(scores, models['Baseline']) for arm, scores in models.items()}
    overall = {arm: model['All'] for arm, model in models.items()}
    metrics = ('F1', 'AUPR')

    def envelope(candidates):
        return {m: max(candidates, key=lambda arm: overall[arm][m]) for m in metrics}

    best_1, best_2 = envelope(SINGLES), envelope(DOUBLES)
    comparisons = [
        *[(f'{arm} − Baseline', arm, {m: 'Baseline' for m in metrics}) for arm in SINGLES],
        *[(f'{arm} − Best-1', arm, best_1) for arm in DOUBLES],
        ('ABC-fixed − Best-2', 'ABC-fixed', best_2),
        ('Unified-Ours − Best-2', 'Unified-Ours', best_2),
        ('Unified-Ours − ABC-fixed', 'Unified-Ours', {m: 'ABC-fixed' for m in metrics}),
    ]
    by_step = {}
    for label, arm, references in comparisons:
        delta = {m: overall[arm][m]-overall[references[m]][m] for m in metrics}
        by_step[label] = dict(delta=delta, metricwise_references=references,
                              dual_positive=all(value > 0. for value in delta.values()))
    best1_delta = {m: overall[best_1[m]][m]-overall['Baseline'][m] for m in metrics}
    best2_delta = {m: overall[best_2[m]][m]-overall[best_1[m]][m] for m in metrics}
    chain = bool(by_step['Unified-Ours − Best-2']['dual_positive']
                 and all(value > 0 for value in (*best1_delta.values(), *best2_delta.values())))
    return paired, dict(metricwise_best_single=best_1, metricwise_best_pair=best_2, steps=by_step,
                        envelope_best1_minus_baseline=best1_delta, envelope_best2_minus_best1=best2_delta,
                        strict_envelope_chain=chain)


def overlap(sets):
    return {a: {b: dict(intersection=len(x & y), union=len(x | y),
                         jaccard=len(x & y)/len(x | y) if x | y else None)
                for b, y in sets.items()} for a, x in sets.items()}


def cross_backbones(reports, locks):
    archive = b12.ARCHIVE/'summary.json'
    summary = read(archive)
    for seed in SEEDS:
        if summary['seeds'][str(seed)]['test_row_sha256'] != hash_index(locks[seed][0][2]):
            raise ValueError('FP32 HDN comparison is not on the locked outer rows')
    hdn = {str(s): summary['seeds'][str(s)]['metrics']['HDN'] for s in SEEDS}
    matched = {m: stage5a.mean_sd([hdn[str(s)][m] for s in SEEDS]) for m in ('F1','AUPR')}
    per_seed_delta = {str(s): {m: reports[s]['models']['Unified-Ours']['All'][m]-hdn[str(s)][m]
                              for m in ('F1', 'AUPR')} for s in SEEDS}
    deltas = {m: stage5a.mean_sd([per_seed_delta[str(s)][m] for s in SEEDS]) for m in ('F1', 'AUPR')}
    np.testing.assert_array_equal(np.round([100*matched[m]['mean'] for m in ('F1','AUPR')],2), [62.71,67.88])
    workspace = Path(__file__).resolve().parents[1]
    panel = workspace/'iteration_v2/01_盲测输入包_纯对比实验与HDN源码与任务事实.md'
    sa = workspace/'三个问题梳理_递进消融版.md'
    return dict(
        hdn_50_epoch=dict(per_seed=hdn, per_seed_delta=per_seed_delta, mean_sd=matched, delta=deltas,
                          source=str(archive), sha256=sha(archive)),
        historical=[
            dict(name='SA-DDI', seeds=[42,1002,1005], n=3, F1=.5034, AUPR=.5713, source=str(sa)),
            dict(name='Uni-Mol', seeds=None, n=3, F1=.5080, AUPR=None, source=str(panel)),
            dict(name='MKG-FENN', seeds=None, n=2, F1=.5365, AUPR=None, source=str(panel)),
            dict(name='STNN-DDI', seeds=None, n=2, F1=.3779, AUPR=None, source=str(panel)),
        ], source_hashes={str(p): sha(p) for p in (panel, sa)})


def merge_report(reports, locks, calibrated, source):
    pooled = {}
    for report in reports.values():
        report['paired_vs_baseline'], report['progression'] = compare_models(report['models'])
        fixed = {k: set(v['corrected']) for k, v in report['corrections'].items()}
        report['jaccard'] = overlap(fixed)
        for model, rows in fixed.items():
            pooled.setdefault(model,set()).update((report['seed'], row) for row in rows)
    aggregate = {model: stage5d.summarize([reports[s]['paired_vs_baseline'][model] for s in SEEDS])
                 for model in MODELS}
    missing = {g: {flag: {side: {m: stage5a.mean_sd([reports[s]['missing'][g][flag][side][m] for s in SEEDS])
                                 for m in SUMMARY_NAMES} for side in ('arm','baseline','delta')}
                   for flag in ('annotated','missing')} for g in ('All','G1','G2','G3')}
    progress = {name: dict(dual_positive_seeds=[s for s in SEEDS if reports[s]['progression']['steps'][name]['dual_positive']],
                           mean_paired_delta={m: stage5a.mean_sd([reports[s]['progression']['steps'][name]['delta'][m]
                                                                 for s in SEEDS]) for m in ('F1','AUPR')})
                for name in reports[SEEDS[0]]['progression']['steps']}
    return dict(
        seeds=list(SEEDS), models=list(MODELS), per_seed={str(k): v for k,v in reports.items()}, aggregate=aggregate,
        progression=dict(steps=progress, strict_envelope_chain_seeds=[s for s in SEEDS
                    if reports[s]['progression']['strict_envelope_chain']],
                    best_definition='Per-seed per-metric maximum used as an evaluation threshold only'),
        missing_targets=dict(aggregate=missing, source=source), jaccard_pooled=overlap(pooled),
        comparison=cross_backbones(reports,locks), calibration={
            str(s): dict(selected=calibrated[s]['selected'], source=calibrated[s]['source'],
                         inner=read(OUTPUT/'inner-b12'/f'seed-{s}'/'metrics.json'),
                         rule=calibrated[s]['rule'], row_sha256=calibrated[s]['calibration_rows_sha256'],
                         eligible_cold_rows=calibrated[s]['eligible_cold_rows'],
                         active_rows_by_band=calibrated[s]['active_rows_by_similarity_band'],
                         prelim_inner=calibrated[s]['fixed_prelim_inner'],
                         outer_test_used_for_selection=False,
                         calibration_sha256=sha(OUTPUT/'inner-b12'/f'seed-{s}'/'calibration.json'))
            for s in SEEDS})


def markdown(report):
    def row(values):
        return '| ' + ' | '.join(map(str,values)) + ' |'

    def table(header, records):
        return [row(header), row(['---']*len(header)), *(row(r) for r in records)]

    def pct(value, signed=False):
        return '—' if value is None else format(100*value, '+.2f' if signed else '.2f')

    def summary_values(cell):
        return [*(show(cell['arm'][m]) for m in SUMMARY_NAMES), *(show(cell['delta'][m],True) for m in SUMMARY_NAMES)]

    def seed_values(cell):
        return [*(pct(cell['arm'][m]) for m in SUMMARY_NAMES), *(pct(cell['delta'][m],True) for m in SUMMARY_NAMES)]

    aggregate = report['aggregate']
    columns = ['F1 %','AP %','Recall %','ΔF1','ΔAP','ΔRecall']
    layers = ('0','1','1','1','2','2','2','3','4')
    lines = ['# 阶段 6 · 统一半参数 HDN 验收', '',
             'C13 先重加权参数模型概率，再与同方向、同搭档的化学历史检索混合。'
             ' 统一门控按同搭档候选最大相似度使用单调分段权重，边界为 0.40 和 0.60。'
             ' 切片 G1/G2/G3 沿用所有训练药的最大相似度口径。', '',
             '均值 ± 样本标准差。Δ 为同种子相对 baseline_fast 的百分点差。', '',
             '## 九路递进主表', '',
             *table(['层','配置',*columns], ([level,model,*summary_values(aggregate[model]['All'])]
                    for level,model in zip(layers,MODELS))),
             '', '## 逐种子主表', '',
             *table(['Seed','配置',*columns], ([s, model, *seed_values(report['per_seed'][str(s)]
                    ['paired_vs_baseline'][model]['All'])] for s in SEEDS for model in MODELS)),
             '', '## 严格递进判定', '',
             'Best-1 和 Best-2 是该种子同层各指标最高值，用于验收。F1 与 AP 的最高值可以来自不同配置。', '',
             *table(['比较','配对 ΔF1','配对 ΔAP','双升种子'],
                    ([name, show(entry['mean_paired_delta']['F1'],True),show(entry['mean_paired_delta']['AUPR'],True),
                      entry['dual_positive_seeds']] for name,entry in report['progression']['steps'].items())),
             '', f"完整严格递进种子 {report['progression']['strict_envelope_chain_seeds']}。", '',
             '## 九切片配对总表', '',
             *table(['配置','切片',*columns], ([name,g,*summary_values(aggregate[name][g])]
                    for name in MODELS for g in SLICES)),
             '', '## 靶点缺失分层', '',
             *table(['切片','冷药注释',*columns], ([g,flag,*summary_values(report['missing_targets']['aggregate'][g][flag])]
                    for g in ('All','G1','G2','G3') for flag in ('annotated','missing'))),
             '', *table(['Seed','切片','冷药注释','冷药数','行数',*columns],
                    ([s,g,flag,cell['cold_drugs'],cell['rows'],*seed_values(cell)]
                     for s in SEEDS for g, pairs in report['per_seed'][str(s)]['missing'].items()
                     for flag,cell in pairs.items())),
             '', '## 内层校准审计', '',
             *table(['Seed','最佳 / 实际轮数','合法内层冷行','α / ε / β','w(G3) / w(G2) / w(G1)',
                     '内层选中 F1 / AP','内层固定 F1 / AP','外层平均 w'],
                    ([s,f"{a['inner']['best_epoch']} / {a['inner']['actual_epochs']}",a['eligible_cold_rows'],
                      a['selected']['prior'],a['selected']['retrieval_weights_G3_G2_G1'],
                      f"{pct(a['selected']['F1'])} / {pct(a['selected']['AUPR'])}",
                      f"{pct(a['prelim_inner']['F1'])} / {pct(a['prelim_inner']['AUPR'])}",
                      f"{report['per_seed'][str(s)]['gate']['mean_weight']:.3f}"]
                      for s in SEEDS for a in (report['calibration'][str(s)],))),
             '', '## 纠错样本 Jaccard', '',
             '以 baseline_fast 预测错误且该配置预测正确为纠错。汇总矩阵按种子和行号区分样本。']
    matrices = {f'Seed {s}':report['per_seed'][str(s)]['jaccard'] for s in SEEDS}
    matrices['合并三种子'] = report['jaccard_pooled']
    for name,cells in matrices.items():
        order = (*SINGLES,'Unified-Ours')
        lines.extend(['', f'### {name}', '',
                      *table(['配置',*order],([a,*[f"{cells[a][b]['jaccard']:.3f}" if cells[a][b]['jaccard'] is not None
                                               else '—' for b in order]] for a in order))])
    h = report['comparison']['hdn_50_epoch']
    lines.extend(['', '## 本地归档横向对照', '',
                  '50 轮 FP32 HDN 使用同一组测试行，给出配对差值。其他历史模型按归档种子数报告描述性均值。'
                  ' — 表示历史汇总中缺少对应 AP。', '',
                  *table(['配置','种子数','F1 %','AP %'],
                         [('Unified Ours',3,show(aggregate['Unified-Ours']['All']['arm']['F1']),
                           show(aggregate['Unified-Ours']['All']['arm']['AUPR'])),
                          ('HDN 50 epoch FP32',3,show(h['mean_sd']['F1']),show(h['mean_sd']['AUPR'])),
                          *[(entry['name'],entry['n'],pct(entry['F1']),pct(entry['AUPR']))
                            for entry in report['comparison']['historical']]]),
                  '', f"Unified Ours 相对 50 轮 FP32 HDN 配对 ΔF1 **{show(h['delta']['F1'],True)} pp**，"
                  f"ΔAP **{show(h['delta']['AUPR'],True)} pp**。", '',
                  *table(['Seed','HDN F1 %','HDN AP %','ΔF1','ΔAP'],
                         ([s,pct(h['per_seed'][str(s)]['F1']),pct(h['per_seed'][str(s)]['AUPR']),
                           pct(h['per_seed_delta'][str(s)]['F1'],True),pct(h['per_seed_delta'][str(s)]['AUPR'],True)]
                          for s in SEEDS)), '',
                  '27 组测试概率已从 NPZ 独立复算 Macro-F1、Macro-AP、Macro-Recall，最大绝对误差 0.0。'])
    return '\n'.join(lines) + '\n'


def evaluate(prelim_only):
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        rows, _, split, _ = data()
        locked = {seed:locked_split(rows, split, seed) for seed in SEEDS}
        calibrated = {}
        if not prelim_only:
            for seed in SEEDS:
                inner = locked_inner(seed, locked[seed])
                inner_fingerprints, _ = chemistry(set.union(*(drug_ids(p) for p in inner[0])))
                calibrated[seed] = calibrate(seed, inner, inner_fingerprints)
            save_json(OUTPUT/'calibration-lock.json', {
                str(s):sha(OUTPUT/'inner-b12'/f'seed-{s}'/'calibration.json') for s in SEEDS}, identical=True)
        fingerprints, sizes = chemistry(drug_ids(rows))
        targets, source = raw_targets() if not prelim_only else (None, None)
        reports = {}
        for seed in SEEDS:
            ref = stage5d.references(seed, locked[seed], fingerprints, sizes)
            reports[seed] = score_seed(seed, locked[seed], ref, fingerprints, calibrated.get(seed), targets)
        if prelim_only:
            result = {arm: {m: stage5a.mean_sd([reports[s][arm]['All'][m] for s in SEEDS])
                            for m in SUMMARY_NAMES} for arm in MODELS[:-1]}
            save_json(OUTPUT/'fixed-eight-path-check.json', {
                'seeds':list(SEEDS), 'fixed_weights':{str(s):FIXED[s] for s in SEEDS},
                'per_seed':{str(k):v for k,v in reports.items()}, 'aggregate':result})
            say('Fixed eight paths ' + json.dumps({arm: [stats['F1']['mean'],stats['AUPR']['mean']]
                                                  for arm,stats in result.items()}))
            return
        report = merge_report(reports, locked, calibrated, source)
        save_json(OUTPUT/'summary.json', report)
        pending = OUTPUT/'summary.pending.md'
        pending.write_text(markdown(report),encoding='utf-8')
        pending.replace(OUTPUT/'summary.md')
        say(f'Stage 6 complete {OUTPUT}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train-inner', action='store_true')
    mode.add_argument('--fixed-eight-only', action='store_true')
    mode.add_argument('--evaluate', action='store_true')
    mode.add_argument('--run-all', action='store_true')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.seed is not None and not args.train_inner:
        parser.error('--seed applies to --train-inner')
    if args.train_inner or args.run_all:
        training_main(args.seed)
    if not args.train_inner:
        evaluate(args.fixed_eight_only)


if __name__ == '__main__':
    main()

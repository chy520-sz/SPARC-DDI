"""Frozen three-seed mechanism ablation. Smoke runs seed 42 with four paired draws."""

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs
from scipy.sparse import csr_matrix
from scipy.special import xlogy
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from audit_p42_repeat import read_json
from audit_p83_label_transfer import K, mechanism_matrix, partner_index
from benchmark_stage1_negatives import hash_array
from evaluate_long_tail_three_seeds_openset import FOCAL_GATE, OUT as WAVE_B, S1_GATE, make_backbone
from evaluate_long_tail_three_seeds_stage2 import ROOT, summarize
from evaluate_nonparametric_ddi86 import p10_fusion
from evaluate_open_set_screening import (
    ARCHIVE, BASE, CALIBRATION, FUSION, Grid, GridVotes, N_CLASSES, REPLICATES, SEEDS,
    case_inputs, cohort, weighted_mean)
from evaluate_route2_f1 import EXPERTS as S2_EXPERTS, StackInputs, Streams, check_probabilities, replay, save_json
from evaluate_single_cold_p10_gate import full_support, neighbor_quality
from evaluate_stage1_gate import (
    EXPERTS as S1_EXPERTS, FEATURES as S1_FEATURES, LINEAR, NONPARAM_LINEAR, OUT as PHASE5,
    PHASE3, adjacency_from, assert_artifact, bootstrap_binary, build_streams, joint_draws,
    paired, phase3_cache, predict_gate)
from evaluate_tail_focal_logit_adjusted_combo import load_cached_focal, load_cached_stage2
from nonparametric_ddi86 import GRAPH_K, WALK_DECAY, top_weights
from p14_aligned_metrics import metric_draws
from p1_group_metrics import cluster_counts
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import SA_DDI

HERE = Path(__file__).resolve().parent
OUT = ARCHIVE / 'mechanism-ablation'
R_STAGE2, R_OPENSET = 5, 3
ROLES = ('target', 'enzyme', 'transporter')
RANDOM, EMPTY = 'random_mapping', 'no_mechanism'
CONDITIONS = (*ROLES, 'all_mech', EMPTY, RANDOM)
MATCHED = {42: (40, 95), 1002: (50, 110), 1005: (46, 102)}
NONPARAM = 'S1_gate_nonparam'
COMBO = f'{FOCAL_GATE} × MetaStack[logit-adj+prior]'
SYSTEMS = {
    'E2E_Nonparam_BothGated': (NONPARAM, 'S2_nonparam_stack'),
    f'{S1_GATE} × P10[ce]': (S1_GATE, 'S2_p10'),
    f'{S1_GATE} × MetaStack[ce]': (S1_GATE, 'S2_meta_stack'),
    COMBO: (FOCAL_GATE, 'restored_stack'),
}
CLASSES = np.arange(N_CLASSES)


def annotated(ids, profiles):
    return np.array([bool(profiles.get(d)) for d in ids])


def channels_for(channels):
    result = {role: channels['bio2rdf_'+role]['profiles'] for role in ROLES}
    union = defaultdict(set)
    for prefix, role in zip(('T:', 'E:', 'Tr:'), ROLES):
        for drug, profile in result[role].items():
            if profile:
                union[drug].update(prefix+p for p in profile)
    result.update(all_mech=dict(union), no_mechanism={})
    return result


def shuffled(grid, profiles, seed, repeat):
    result, audit = {}, {}
    for side, ids in enumerate((grid.known, grid.cold)):
        drugs = ids[annotated(ids, profiles)]
        key = [202604, seed, side, repeat]
        order = np.random.default_rng(key).permutation(len(drugs))
        if len(drugs) >= 2 and np.array_equal(order, np.arange(len(drugs))):
            order = np.roll(order, 1)
        for drug, source in zip(drugs, drugs[order]):
            result[drug] = profiles[source]
        np.testing.assert_array_equal(annotated(ids, result), annotated(ids, profiles))
        np.testing.assert_array_equal(sorted(len(result[d]) for d in drugs),
                                      sorted(len(profiles[d]) for d in drugs))
        audit[('known', 'cold')[side]] = dict(rng=key, order_sha256=hash_array(order),
                                               unchanged_profiles=sum(result[d] == profiles[d] for d in drugs))
    return result, audit


def panels(seed, grid, profiles):
    common = set.intersection(*(set(profiles[role]) for role in ROLES))
    te = set(profiles['target']) & set(profiles['enzyme'])
    three, two = (np.array([d in ids for d in grid.cold]) for ids in (common, te))
    if len(grid.cold) != 196 or (three.sum(), two.sum()) != MATCHED[seed]:
        raise ValueError(f'Seed {seed} unexpected matched coverage {three.sum()}, {two.sum()}')
    full = np.ones(len(grid.cold), bool)
    yield full, profiles, dict(all=full, common3_cold=three, common2_te_cold=two)
    restricted = {role: {d: p for d, p in mapping.items() if d in common}
                  for role, mapping in profiles.items()}
    yield three, restricted, dict(common3_strict=np.ones(three.sum(), bool))


def type_draws(y, p, cluster, weights, tail, g3, all_classes):
    events = CLASSES if all_classes else np.unique(y)
    values = metric_draws(y, p, cluster, weights, events, None, 'cuda')
    out = dict(macro_f1=values[:, 0], macro_ap=values[:, 1], accuracy=values[:, 2])
    tail_events = events[tail[events]]
    if len(tail_events):
        pred = p.argmax(1)
        hit = pred == y
        def mass(c, labels):
            return weights @ cluster_counts(c, labels, weights.shape[1], N_CLASSES)[:, tail_events]
        tp = mass(cluster[hit], y[hit])
        support = mass(cluster, y)
        out['tail_macro_recall'] = (tp / support).mean(1)
        out['tail_macro_f1'] = (2*tp / (support + mass(cluster, pred))).mean(1)
    if g3.any():
        group = metric_draws(y[g3], p[g3], cluster[g3], weights, np.unique(y[g3]), None, 'cuda')
        out.update(G3_macro_f1=group[:, 0], G3_macro_ap=group[:, 1])
    return out


def closed_scores(train, test, frame, ce, fps, sizes, profiles, selection, fusion, conditional):
    streams = replay(train, test, ce, fps, sizes, profiles, selection, fusion, frame)
    s = streams.scores
    scores = dict(knn=s['target_then_morgan_knn'], p10_diff=s['p10_diffusion_backoff'])
    scores['P10[ce]'] = s['P10']
    for model, key in (('NonparamStack', 'nonparam_stack'), ('MetaStack[ce]', 'meta_stack')):
        fit = conditional['stacks'][key+'_linear']['raw_fit']
        scores[model] = StackInputs(streams, key).predict(slice(None), fit)
    check_probabilities(scores, len(test))
    return scores


def channel_walks(known, cold, hops):
    graph = known.copy()
    np.fill_diagonal(graph, 0)
    incoming = csr_matrix(top_weights(graph, GRAPH_K).T)
    walk = top_weights(cold, GRAPH_K)
    accumulated = walk.copy()
    out = {}
    for step in range(1, max(hops) + 1):
        walk = (incoming @ walk.T).T
        accumulated += WALK_DECAY ** step * walk
        if step in hops:
            out[step] = accumulated.copy()
    return out


def morgan_panel_cache(grid, fps, hops):
    known, cold = grid.known, grid.cold
    n = len(known)
    reference = [fps[d] for d in known]
    ids = np.r_[known, cold]
    morgan = np.asarray([DataStructs.BulkTanimotoSimilarity(fps[d], reference) for d in ids])
    train_m, cold_m = morgan[:n], morgan[n:]
    return train_m, cold_m, channel_walks(train_m, cold_m, hops)


def grid_conditionals_pair(train, grid, cold_sim, diffusion, hdn_ce, hdn_restored, settings, fusion, calibration):
    """Compute CE and restored conditionals in one shared nonparametric pass per 8-drug block."""
    cold_count = len(grid.cold)
    n = len(grid.known)
    result = {name: np.empty(hdn_ce.shape, dtype=np.float32)
              for name in ('S2_nonparam_stack', 'S2_p10', 'S2_meta_stack', 'restored_stack')}
    prior = np.bincount(train.Y, minlength=N_CLASSES).astype(float) / len(train)
    bank, support = partner_index(train, grid.known), full_support(train)
    meta_fit = calibration['stacks']['meta_stack_linear']['raw_fit']
    nonparam_fit = calibration['stacks']['nonparam_stack_linear']['raw_fit']
    prop_hop = settings['target_then_morgan_propagation']
    needed_ks = sorted({settings['target_knn'], settings['morgan_knn']} - {K})
    for first in range(0, cold_count, 8):
        stop = min(cold_count, first + 8)
        take = slice(first * grid.width, stop * grid.width)
        retrieval = GridVotes(grid, first, stop, bank, prior, cold_sim)
        fixed, (chemical, target) = retrieval.knn(K)
        lookup = fixed['target_then_morgan_knn']
        knn = {K: fixed}
        for k in needed_ks:
            knn[k] = retrieval.knn(k)[0]
        chem_vote, chem_support = retrieval.vote(diffusion['morgan', prop_hop][first:stop])
        target_vote, target_support = retrieval.vote(diffusion['target', prop_hop][first:stop])
        propagation = np.where(target_support[:, None], target_vote, chem_vote)
        prop_support = target_support | chem_support
        frame = pd.DataFrame(dict(partner=np.tile(grid.known, 2 * (stop - first)),
                                  cold_role=np.tile(np.repeat(('head', 'tail'), n), stop - first)))
        geometry = neighbor_quality(retrieval, frame, support, target)
        best = {name: np.zeros(len(frame)) for name in ('target', 'morgan')}
        for offsets, ix, _ in retrieval.groups:
            for name in best:
                best[name][offsets] = retrieval.similarities[name][ix].max(1)
        lookup_max = lookup.max(1)
        lookup_ent = -xlogy(lookup, lookup).sum(1)
        active = np.column_stack((target, chemical, prop_support, np.ones((len(frame), 2), dtype=bool)))
        base_experts = (knn[settings['target_knn']]['target_knn'], knn[settings['morgan_knn']]['morgan_knn'],
                        propagation, retrieval.prior)

        def make_streams(local_hdn):
            features = np.column_stack((geometry, lookup_max, local_hdn.max(1),
                                        .5 * np.abs(lookup - local_hdn).sum(1), lookup_ent,
                                        -xlogy(local_hdn, local_hdn).sum(1), best['target'], best['morgan'],
                                        target, chemical))
            experts = dict(zip(S2_EXPERTS, (*base_experts, local_hdn)))
            return Streams(frame, experts, features, active, target, chemical)

        ce_local = hdn_ce[take]
        ce_streams = make_streams(ce_local)
        result['S2_p10'][take] = p10_fusion(ce_local, fixed, chemical, target, fusion)
        result['S2_nonparam_stack'][take] = StackInputs(ce_streams, 'nonparam_stack').predict(slice(None), nonparam_fit)
        result['S2_meta_stack'][take] = StackInputs(ce_streams, 'meta_stack').predict(slice(None), meta_fit)
        res_streams = make_streams(hdn_restored[take])
        result['restored_stack'][take] = StackInputs(res_streams, 'meta_stack').predict(slice(None), meta_fit)
    return result


def open_scores(train, grid, train_sim, cold_sim, morgan_walks, adjacency, cached, settings, locks):
    hops = {4, settings['target_then_morgan_propagation'], settings['p10_diffusion_backoff']}
    mech_walks = channel_walks(train_sim[1], cold_sim[1], hops)
    diffusion = {**{('morgan', h): w for h, w in morgan_walks.items()},
                 **{('target', h): w for h, w in mech_walks.items()}}
    streams = build_streams(grid, adjacency, cold_sim, diffusion, cached['bce'])
    first = {k: streams.fixed[k].astype(np.float32) for k in ('S1_knn', 'S1_diff')}
    fits = locks['gate']['fits']
    pos = np.arange(grid.size)
    first[NONPARAM] = predict_gate(streams, pos, fits[NONPARAM_LINEAR])[0].astype(np.float32)
    first[S1_GATE] = predict_gate(streams, pos, fits[LINEAR])[0].astype(np.float32)
    experts, features = streams.experts.copy(), streams.features.copy()
    experts[:, S1_EXPERTS.index('S1_hdn')] = cached['focal']
    features[:, S1_FEATURES.index('diff_hdn_abs_gap')] = np.abs(streams.fixed['S1_diff'] - cached['focal'])
    focal_streams = replace(streams, experts=experts, features=features)
    first[FOCAL_GATE] = predict_gate(focal_streams, pos, fits[LINEAR])[0].astype(np.float32)
    for p in first.values():
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError('Invalid binary probabilities')
    del streams, focal_streams, experts, features
    second = grid_conditionals_pair(train, grid, cold_sim, diffusion, cached['ce'], cached['restored'],
                                    settings, locks['fusion'], locks['conditional'])
    check_probabilities(second, grid.size)
    return first, second


def subset_draws(name, mask, grid, test, positions, g3, weights, tail, closed, opened):
    # Restrict complete cold-drug blocks. Reindex pair-event codes locally, retaining multilabel rows.
    row_drug = positions // grid.width
    take = mask[row_drug]
    cluster = mask.cumsum()[row_drug[take]] - 1
    labels = test.Y.to_numpy()[take]
    events = np.unique(labels)
    tail_events = events[tail[events]]
    w = weights[:, mask]
    group = g3[mask]
    full = name == 'all'
    data = {'stage2': {arm: type_draws(labels, p[take], cluster, w, tail, group[cluster], full)
                       for arm, p in closed.items()}}
    support = dict(test_rows=len(labels), observed_classes=len(events), observed_tail_classes=len(tail_events),
                   g3_cold=int(group.sum()), candidate_pairs=int(mask.sum()*grid.width))
    if opened is None:
        return data, support
    first, second = opened
    local = cluster * grid.width + positions[take] % grid.width
    codes = np.unique(local*N_CLASSES + labels)
    truth = np.zeros(support['candidate_pairs'], bool)
    truth[local] = True
    indices = np.repeat(mask, grid.width)
    binary = {arm: p if full else p[indices] for arm, p in first.items()}
    gpu = torch.as_tensor(w, device='cuda')
    groups = torch.arange(len(group), device='cuda').repeat_interleave(grid.width)
    # Phase 5 includes a G3 diagnostic here which is outside the binary reporting set.
    group_present = group[cluster].any()
    _, draws = bootstrap_binary(truth, binary, group if group_present else np.ones_like(group), w, gpu, groups)
    for arm, values in draws.items():
        for key in ('recall_at_50', 'recall_at_200', 'G3_macro_aupr'):
            del values[key]
        if not full:
            auc = np.array([roc_auc_score(y, p) if y.any() and not y.all() else np.nan
                            for y, p in zip(truth.reshape(len(group), -1), binary[arm].reshape(len(group), -1))])
            values['macro_auroc'] = weighted_mean(auc, w)
    data['stage1'] = draws
    data['stage3'] = {}
    for system, (s1, s2) in SYSTEMS.items():
        conditional = second[s2] if full else second[s2][indices]
        joint = binary[s1][:, None] * conditional
        _, values = joint_draws(joint, codes, groups, group if group_present else np.ones_like(group),
                                tail if full or not len(tail_events) else np.isin(CLASSES, tail_events), w, gpu)
        del joint, conditional
        if not full:
            # Absent classes contribute exactly zero in the fixed-86 implementation.
            values['macro_aupr'] *= N_CLASSES / len(events)
        if not group_present:
            del values['G3_macro_aupr']
        if not len(tail_events):
            del values['tail_macro_aupr']
        for key in ('recall_at_50', 'recall_at_200'):
            del values[key]
        data['stage3'][system] = values
    return data, support


def verify_reference(data, records):
    a, b = records['wave_a']['layers'], records['wave_b']['layers']
    references = {
        'stage1': {arm: b['stage1'][NONPARAM_LINEAR if arm == NONPARAM else arm]
                   for arm in data['stage1']},
        'stage2': dict(knn=a['p10']['target_then_morgan_knn'], p10_diff=a['p10']['p10_diffusion_backoff'],
                       NonparamStack=a['meta_stack']['nonparam_stack_linear'],
                       **{'P10[ce]': a['p10']['P10[ce]'], 'MetaStack[ce]': a['meta_stack']['MetaStack[ce]']}),
        'stage3': {'E2E_Nonparam_BothGated': b['stage3d']['E2E_Nonparam_BothGated'],
                   f'{S1_GATE} × P10[ce]': b['stage3b']['P10[ce]'],
                   f'{S1_GATE} × MetaStack[ce]': b['stage3c']['MetaStack[ce]'],
                   COMBO: records['addon']['layers']['addon'][COMBO.replace('logit-adj+', 'logit-adjusted+')]},
    }
    errors = {}
    for stage, arms in references.items():
        for arm, ref in arms.items():
            for metric, values in data[stage][arm].items():
                error = abs(float(values[0])-ref['metrics'][metric])
                if not error < 1e-6:
                    raise ValueError(f'Archive mismatch {stage} {arm} {metric} {error}')
                errors[f'{stage}/{arm}/{metric}'] = error
    return errors


def load_scores(seed, case, records):
    train, test, grid, split, hashes = case
    a, b, p3 = records['wave_a'], records['wave_b'], records['phase3']
    adjacency = adjacency_from(train, grid.known)
    _, bce, ce, cache = phase3_cache(seed, grid, adjacency, p3, split, hashes)
    if a['split'] != split or b['inputs']['split'] != split or cache != b['phase3_caches']:
        raise ValueError('Wave A/B split or Phase 3 cache mismatch')
    for key in ('stage1_scores', 'stage1_score_lock', 'stage2_logit-adjusted', 'stage2_logit-adjusted_lock'):
        artifact = b['artifacts'][key]
        assert_artifact(Path(artifact['path']), artifact)
    folder = WAVE_B / f'seed-{seed}'
    focal = load_cached_focal(folder, grid, adjacency)
    raw = load_cached_stage2(folder, 'logit-adjusted', grid)
    counts = np.bincount(train.Y, minlength=N_CLASSES)
    np.testing.assert_array_equal(counts, a['class_counts'])
    restored = make_backbone('logit-adjusted+prior', {'logit-adjusted': raw}, counts, {})
    pos, events, _ = grid.map_test(test)
    if hash_array(pos) != p3['test_rows_to_grid_sha256'] or hash_array(events) != p3['pair_events_sha256']:
        raise ValueError('Grid differs from archived labels')
    source = a['runs']['ce']['files']['test-scores.npz']
    assert_artifact(Path(source['path']), source)
    with np.load(source['path']) as z:
        np.testing.assert_array_equal(z['row'], test.index)
        np.testing.assert_array_equal(z['y'], test.Y)
        closed = z['p']
    np.testing.assert_allclose(ce[pos], closed, atol=2e-5, rtol=0)
    return adjacency, dict(bce=bce, focal=focal, ce=ce, restored=restored), closed, counts, pos


def collapse(samples, draws):
    layers, shared, deviations = {}, {}, {}
    for layer, arms in samples.items():
        layers[layer], deviations[layer] = {}, {}
        for arm, repeats in arms.items():
            arrays = {k: np.stack([s[k] for s in repeats]) for k in repeats[0]}
            if any(not np.isfinite(a).all() or a.shape[1] != 1+2*draws for a in arrays.values()):
                raise ValueError(f'Invalid estimates for {layer} {arm}')
            deviations[layer][arm] = {k: float(a[:, 0].std()) for k, a in arrays.items()}
            arms[arm] = {k: a.mean(0) for k, a in arrays.items()}
        for arm, metrics in arms.items():
            refs = ['target', EMPTY, RANDOM]
            if arm == 'enzyme':
                refs.append('transporter')
            contrasts = {}
            for ref in refs:
                if arm != ref:
                    contrasts[ref], d = paired(metrics, arms[ref], draws)
                    shared.update({f'{layer}/{arm}/{ref}/{k}': v for k, v in d.items()})
            layers[layer][arm] = dict(metrics={k: float(v[0]) for k, v in metrics.items()},
                                      paired_differences=contrasts, perm_std=deviations[layer][arm])
    return layers, shared


def evaluate_seed(seed, case, records, locks, profiles, fps, sizes, global_weights, inputs, smoke):
    start = perf_counter()
    folder = OUT / ('smoke' if smoke else '') / f'seed-{seed}'
    dest, samples_file = folder/'results.json', folder/'shared-bootstrap.npz'
    train, test, grid, split, _ = case
    adjacency, cached, closed_ce, counts, positions = load_scores(seed, case, records)
    _, protocol, settings = case_inputs(seed)
    assert_artifact(protocol, records['phase3']['inputs']['baseline'])
    selection = read_json(protocol)['validation']
    if not smoke and dest.exists():
        packet = read_json(dest)
        if packet['inputs'] == inputs and packet['split'] == split:
            assert_artifact(samples_file, packet['shared_bootstrap'])
            with np.load(samples_file) as z:
                return packet, {k: z[k] for k in z.files}
    draws = 4 if smoke else REPLICATES
    weights = np.vstack((np.ones(len(grid.cold)),
                         np.random.default_rng([4078, seed]).exponential(size=(draws, len(grid.cold))),
                         global_weights))
    frame, _ = group_test_drugs(train, test, fps, sizes)
    tail = counts <= np.quantile(counts, .25)
    coverage, permutations, timing, parity = {}, {}, [], {}
    samples = defaultdict(lambda: defaultdict(list))
    for retained, bank, subsets in panels(seed, grid, profiles):
        strict = 'common3_strict' in subsets
        local_grid = Grid(grid.known, grid.cold[retained])
        idx = np.repeat(retained, grid.width)
        rows = retained[positions // grid.width]
        local_test = test.loc[rows]
        local_frame = frame.loc[rows].reset_index(drop=True)
        local_pos, _, _ = local_grid.map_test(local_test)
        panel_cache = cached if not strict else {k: v[idx] for k, v in cached.items()}
        for k in cached:
            np.testing.assert_array_equal(panel_cache[k][local_pos], cached[k][positions[rows]])
        if strict:
            np.testing.assert_allclose(panel_cache['ce'][local_pos], closed_ce[rows], atol=2e-5, rtol=0)
        for name in subsets:
            coverage[name] = defaultdict(list)
        panel = 'strict' if strict else 'full'
        permutations[panel] = []
        hops = {4, settings['target_then_morgan_propagation'], settings['p10_diffusion_backoff']}
        train_morgan, cold_morgan, m_walks = morgan_panel_cache(local_grid, fps, hops)
        all_ids = np.r_[local_grid.known, local_grid.cold]
        n_known = len(local_grid.known)
        for condition in CONDITIONS:
            repetitions = R_STAGE2 if condition == RANDOM and not smoke else 1
            for r in range(repetitions):
                tick = perf_counter()
                if condition == RANDOM:
                    mapping, audit = shuffled(local_grid, bank['target'], seed, r)
                    permutations[panel].append(audit)
                else:
                    mapping = bank[condition]
                known = annotated(local_grid.known, mapping)
                cold = annotated(local_grid.cold, mapping)
                if strict and condition != EMPTY:
                    np.testing.assert_array_equal(known, annotated(local_grid.known, bank['target']))
                    np.testing.assert_array_equal(cold, np.ones(len(cold), bool))
                mech_sim = np.nan_to_num(mechanism_matrix(all_ids, local_grid.known, mapping)[0])
                train_sim, cold_sim = (train_morgan, mech_sim[:n_known]), (cold_morgan, mech_sim[n_known:])
                support = cold_sim[1].max(1) > 0
                if condition == EMPTY and (train_sim[1].any() or support.any()):
                    raise ValueError('Empty profiles produced mechanism neighbors')
                g3 = cold_sim[0].max(1) < .4
                scores = closed_scores(train, local_test, local_frame, closed_ce[rows], fps, sizes, mapping,
                                       selection, locks['fusion'], locks['conditional'])
                if not strict and condition == 'target':
                    source = BASE / f'seed-{seed}' / 'test-scores.npz'
                    assert_artifact(source, records['phase3']['inputs']['source_scores'])
                    with np.load(source) as z:
                        np.testing.assert_array_equal(z['row'], test.index)
                        np.testing.assert_array_equal(z['HDN'], closed_ce)
                        np.testing.assert_allclose(scores['P10[ce]'], z['P10'], atol=1e-7, rtol=0)
                        scores['P10[ce]'] = z['P10']
                closed_seconds = perf_counter()-tick
                opened = None
                if r < R_OPENSET:
                    opened = open_scores(train, local_grid, train_sim, cold_sim, m_walks, adjacency,
                                         panel_cache, settings, locks)
                for name, mask in subsets.items():
                    data, info = subset_draws(name, mask, local_grid, local_test, local_pos, g3,
                                              weights[:, retained], tail, scores, opened)
                    if name == 'all' and condition == 'target':
                        parity = verify_reference(data, records)
                    coverage[name][condition].append(dict(**info, known_annotated=int(known.sum()),
                        cold_annotated=int(cold[mask].sum()), cold_sim_gt_0=int(support[mask].sum()),
                        known_total=len(known), cold_total=int(mask.sum()), repeat=r,
                        known_mask_sha256=hash_array(known), cold_mask_sha256=hash_array(cold[mask])))
                    for stage, models in data.items():
                        for model, metrics in models.items():
                            samples[f'{name}/{stage}/{model}'][condition].append(metrics)
                del opened, scores, train_sim, cold_sim
                elapsed = perf_counter()-tick
                timing.append(dict(panel=panel, condition=condition, repeat=r, seconds=elapsed,
                                   closed_seconds=closed_seconds))
                print(f'seed-{seed} {panel} {condition} r={r} {elapsed:.1f}s', flush=True)
    layers, shared = collapse(samples, draws)
    folder.mkdir(parents=True, exist_ok=True)
    pending = folder/'shared-bootstrap.pending.npz'
    np.savez_compressed(pending, **shared)
    pending.replace(samples_file)
    packet = dict(seed=seed, smoke=smoke, inputs=inputs, split=split, coverage=coverage,
                  permutations=permutations, parity_errors=parity, layers=layers, timing=timing,
                  seconds=perf_counter()-start, shared_bootstrap=fingerprint(samples_file))
    save_json(dest, packet)
    return packet, shared


def run(smoke):
    sys.path.insert(0, str(SA_DDI))
    sys.path.insert(0, str(HERE))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    import train_ddi86
    if Path(train_ddi86.__file__).resolve().parent != HERE or not torch.cuda.is_available():
        raise RuntimeError('Expected repository-local train_ddi86 and CUDA')
    start = perf_counter()
    paths = dict(phase3=PHASE3/'summary.json', phase5=PHASE5/'summary.json',
                 wave_a=ROOT/'stage2/summary.json', wave_b=WAVE_B/'summary.json',
                 addon=WAVE_B/'tail_focal_logit_adjusted_addon.json')
    archives = {k: read_json(p) for k, p in paths.items()}
    inputs = {k: fingerprint(p) for k, p in paths.items()}
    inputs['evaluator'] = fingerprint(Path(__file__))
    p3, b = archives['phase3'], archives['wave_b']
    if (archives['addon']['wave_b_summary'] != inputs['wave_b'] or
            any(b['inputs'][k] != inputs[k] for k in ('phase3', 'phase5', 'wave_a'))):
        raise ValueError('Frozen summary hashes differ')
    files = dict(gate=PHASE5/'calibration.json', fusion=FUSION, conditional=CALIBRATION)
    for k, path in files.items():
        inputs[k] = assert_artifact(path, b['inputs'][k])
    locks = {k: read_json(path) for k, path in files.items()}
    source = SA_DDI/'data/drugbank.tab'
    assert_artifact(source, p3['inputs']['source'])
    mechanism = p3['inputs']['targets']
    channels, provenance, _ = bio2rdf(Path(mechanism[0]['path']).parent)
    if provenance['files'] != mechanism:
        raise ValueError('Bio2RDF provenance mismatch')
    profiles = channels_for(channels)
    rows, _, _ = load_drug_type_data(source, SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    fps, sizes = chemistry(drug_ids(rows))
    seeds = (42,) if smoke else SEEDS
    cases = {seed: cohort(rows, split_single_cold_drug_types, seed) for seed in seeds}
    drugs = sorted({d for case in cases.values() for d in case[2].cold})
    shared = np.random.default_rng([4078, 0]).exponential(size=(4 if smoke else REPLICATES, len(drugs)))
    results, samples = {}, {}
    for seed, case in cases.items():
        records = {k: v['results'][str(seed)] for k, v in archives.items()}
        for k in ('wave_a', 'wave_b'):
            assert_artifact(paths[k].parent/f'seed-{seed}/results.json', records[k]['results_file'])
        w = shared[:, np.searchsorted(drugs, case[2].cold)]
        results[seed], samples[seed] = evaluate_seed(seed, case, records, locks, profiles, fps, sizes, w, inputs, smoke)
    if smoke:
        report = results[42]
        # Three extra open repeats across the two banks cost one third of the six-condition smoke.
        # Allow additional time for the larger bootstrap matrices and closed-only repeats.
        base = sum(t['seconds'] for t in report['timing']) * (5+R_OPENSET)/6
        extra = sum(t['closed_seconds'] for t in report['timing'] if t['condition'] == RANDOM)
        minutes = len(SEEDS)*(base + (R_STAGE2-R_OPENSET)*extra)/60
        print(f'Estimated full runtime {minutes:.0f}–{2*minutes:.0f} minutes '
              '(observed smoke costs scaled by conditions, allowing up to 2x for bootstrap work)')
        print(f"Smoke passed: {len(report['parity_errors'])} target metrics, "
              f"max error {max(report['parity_errors'].values()):.3g}, {perf_counter()-start:.1f}s", flush=True)
        return
    mean = summarize(results, samples)
    write_csv(OUT/'comparison.csv', results, mean)
    save_json(OUT/'summary.json', dict(seeds=list(SEEDS), inputs=inputs, results=results, mean=mean,
              replicates=REPLICATES, random_repeats=dict(stage2=R_STAGE2, openset=R_OPENSET),
              bootstrap=dict(seed=[4078, 'seed'], shared=[4078, 0], cold_drugs=len(drugs)),
              comparison=fingerprint(OUT/'comparison.csv'), seconds=perf_counter()-start))


def write_csv(path, results, mean):
    pending = path.with_suffix('.pending.csv')
    with pending.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('scope', 'subset', 'stage', 'model', 'condition', 'metric', 'point',
                         'reference', 'difference_pp', 'ci_low_pp', 'ci_high_pp', 'perm_std'))
        tables = {f'seed-{s}': r['layers'] for s, r in results.items()}
        for scope, layers in dict(tables, mean=mean).items():
            for layer, arms in layers.items():
                for arm, row in arms.items():
                    for ref, contrasts in row['paired_differences'].items():
                        for key, ci in contrasts.items():
                            writer.writerow((scope, *layer.split('/'), arm, key, row['metrics'][key], ref,
                                             ci['estimate'], *ci['confidence_interval'], row.get('perm_std', {}).get(key)))
    pending.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(parser.parse_args().smoke)

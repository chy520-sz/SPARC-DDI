"""Zero-retraining evaluation of S1_gate[tail_focal] x logit-adjusted(+prior) Stage 2 on frozen 3-seed grids."""

import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from audit_p42_repeat import read_json
from benchmark_stage1_negatives import NEG_RATIO, hash_array
from evaluate_long_tail_three_seeds_openset import (
    CHAMPION,
    FOCAL_GATE,
    NONPARAM_BOTH,
    OUT,
    S1_GATE,
    grid_conditionals,
    make_backbone,
    tail_labels,
)
from evaluate_long_tail_three_seeds_stage2 import ROOT, summarize
from evaluate_open_set_screening import (
    CALIBRATION,
    FUSION,
    N_CLASSES,
    REPLICATES,
    SEEDS,
    case_inputs,
    cohort,
    setup,
    walks,
)
from evaluate_route2_f1 import save_json
from evaluate_stage1_gate import (
    EXPERTS,
    FEATURES,
    LINEAR,
    NONPARAM_LINEAR,
    OUT as PHASE5,
    PHASE3,
    assert_artifact,
    build_streams,
    joint_draws,
    paired,
    phase3_cache,
    predict_gate,
)
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import SA_DDI

HERE = Path(__file__).resolve().parent
OUT_PATH = OUT / 'tail_focal_logit_adjusted_addon.json'

NEW_COMBOS = (
    (f'{FOCAL_GATE} × MetaStack[logit-adjusted]', FOCAL_GATE, 'MetaStack[logit-adjusted]'),
    (f'{FOCAL_GATE} × MetaStack[logit-adjusted+prior]', FOCAL_GATE, 'MetaStack[logit-adjusted+prior]'),
    (f'{FOCAL_GATE} × P10[logit-adjusted]', FOCAL_GATE, 'P10[logit-adjusted]'),
    (f'{FOCAL_GATE} × P10[logit-adjusted+prior]', FOCAL_GATE, 'P10[logit-adjusted+prior]'),
)

REF_SPECS = (
    (NONPARAM_BOTH, 'stage3d'),
    (CHAMPION, 'stage3c'),
    (f'{FOCAL_GATE} × {CHAMPION}', 'stage3d'),
    ('MetaStack[logit-adjusted]', 'stage3c'),
    ('MetaStack[logit-adjusted+prior]', 'stage3c'),
    ('P10[logit-adjusted]', 'stage3b'),
    ('P10[logit-adjusted+prior]', 'stage3b'),
)


def load_cached_focal(folder, grid, adjacency):
    path = folder / 'stage1_tail_focal_scores.npz'
    manifest = read_json(path.with_suffix('.json'))
    assert_artifact(path, manifest['scores'])
    density = int(adjacency.sum()) / (len(grid.known) * (len(grid.known) - 1))
    shift = logit(density) - logit(1 / (1 + NEG_RATIO))
    with np.load(path) as source:
        np.testing.assert_array_equal(source['known_drugs'], grid.known)
        np.testing.assert_array_equal(source['cold_drugs'], grid.cold)
        np.testing.assert_array_equal(source['prior_shift'], shift)
        logits = source['logits']
        p = expit(logits.astype(float) + shift)
        np.testing.assert_array_equal(p.astype(np.float32), source['S1_hdn'])
    return p


def load_cached_stage2(folder, arm, grid):
    path = folder / f's2_{arm}.npy'
    manifest = read_json(path.with_suffix('.json'))
    assert_artifact(path, manifest['scores'])
    arr = np.load(path, mmap_mode='r')
    if arr.dtype != np.float32 or arr.shape != (grid.size, N_CLASSES):
        raise ValueError(f'Invalid cached Stage 2 array at {path}')
    return arr


def run():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for locked GPU joint_draws')
    sys.path.insert(0, str(SA_DDI))
    sys.path.insert(0, str(HERE))
    from dataset import load_drug_type_data, split_single_cold_drug_types

    start = perf_counter()
    p3 = read_json(PHASE3 / 'summary.json')
    wave_b = read_json(OUT / 'summary.json')
    calibration = read_json(PHASE5 / 'calibration.json')
    fusion = read_json(FUSION)
    condition = read_json(CALIBRATION)

    source = assert_artifact(SA_DDI / 'data/drugbank.tab', p3['inputs']['source'])
    mechanism = p3['inputs']['targets']
    channels, provenance, _ = bio2rdf(Path(mechanism[0]['path']).parent)
    if provenance['files'] != mechanism:
        raise ValueError('Bio2RDF files differ from frozen archive')
    profiles = channels['bio2rdf_target']['profiles']

    rows, _, _ = load_drug_type_data(Path(source['path']), SA_DDI / 'data/preprocessed/drugbank/drug_data.pkl')
    cases = {seed: cohort(rows, split_single_cold_drug_types, seed) for seed in SEEDS}
    del rows

    drugs = sorted({drug for _, _, grid, _, _ in cases.values() for drug in grid.cold})
    shared_index = {d: i for i, d in enumerate(drugs)}
    shared_weights = np.random.default_rng([4078, 0]).exponential(size=(REPLICATES, len(drugs)))

    results, replicate_archive = {}, {}
    fit = calibration['fits']

    for seed in SEEDS:
        seed_start = perf_counter()
        key = str(seed)
        folder = OUT / f'seed-{seed}'
        train, test, grid, split, hashes = cases[seed]
        _, _, settings = case_inputs(seed)
        p3_seed = p3['results'][key]
        wb_seed = wave_b['results'][key]

        _, _, adjacency, train_sim, cold_sim = setup(train, grid, profiles)
        fixed, bce, ce, _ = phase3_cache(seed, grid, adjacency, p3_seed, split, hashes)
        diffusion = walks(
            train_sim,
            cold_sim,
            {4, settings['target_then_morgan_propagation'], settings['p10_diffusion_backoff']},
        )
        streams = build_streams(grid, adjacency, cold_sim, diffusion, bce)
        focal = load_cached_focal(folder, grid, adjacency)

        pos = np.arange(grid.size)
        stage1 = {
            NONPARAM_LINEAR: predict_gate(streams, pos, fit[NONPARAM_LINEAR])[0].astype(np.float32),
            S1_GATE: predict_gate(streams, pos, fit[LINEAR])[0].astype(np.float32),
        }
        experts, features = streams.experts.copy(), streams.features.copy()
        experts[:, EXPERTS.index('S1_hdn')] = focal
        features[:, FEATURES.index('diff_hdn_abs_gap')] = np.abs(streams.fixed['S1_diff'] - focal)
        modified = replace(streams, experts=experts, features=features)
        stage1[FOCAL_GATE] = predict_gate(modified, pos, fit[LINEAR])[0].astype(np.float32)
        g3 = streams.g3.copy()
        del streams, modified, experts, features, focal, train_sim, bce, fixed

        positions, events, _ = grid.map_test(test)
        if hash_array(events) != p3_seed['pair_events_sha256']:
            raise ValueError(f'Seed {seed} pair_events hash mismatch')

        counts = np.bincount(train.Y, minlength=N_CLASSES)
        tail = counts <= np.quantile(counts, .25)
        np.testing.assert_array_equal(np.flatnonzero(tail) + 1, p3_seed['tail_classes'])
        tail_labels(events, tail, grid.size)

        weights = np.vstack((
            np.ones(len(grid.cold)),
            np.random.default_rng([4078, seed]).exponential(size=(REPLICATES, len(grid.cold))),
            shared_weights[:REPLICATES, [shared_index[d] for d in grid.cold]],
        ))
        gpu_weights = torch.as_tensor(weights, device='cuda')
        clusters = torch.arange(len(grid.cold), device='cuda').repeat_interleave(grid.width)

        point, draws = {}, {}

        def evaluate_arm(name, existence_name, conditional):
            print(f'seed-{seed} {name}', flush=True)
            prob = stage1[existence_name][:, None] * conditional
            point[name], draws[name] = joint_draws(prob, events, clusters, g3, tail, weights, gpu_weights)

        # CE reference conditionals (for Nonparam_BothGated, MetaStack[ce], S1_gate[tail_focal] x MetaStack[ce])
        ce_cond = grid_conditionals(
            train, grid, cold_sim, diffusion, ce, settings, fusion, condition, ('S2_nonparam_stack', 'S2_meta_stack')
        )
        evaluate_arm(NONPARAM_BOTH, NONPARAM_LINEAR, ce_cond.pop('S2_nonparam_stack'))
        meta_ce = ce_cond.pop('S2_meta_stack')
        evaluate_arm(CHAMPION, S1_GATE, meta_ce)
        evaluate_arm(f'{FOCAL_GATE} × {CHAMPION}', FOCAL_GATE, meta_ce)
        del meta_ce, ce_cond, ce

        # Logit-adjusted and Logit-adjusted+prior conditionals
        raw = {'logit-adjusted': load_cached_stage2(folder, 'logit-adjusted', grid)}
        for backbone in ('logit-adjusted', 'logit-adjusted+prior'):
            hdn = make_backbone(backbone, raw, counts, {})
            cond = grid_conditionals(
                train, grid, cold_sim, diffusion, hdn, settings, fusion, condition, ('S2_p10', 'S2_meta_stack')
            )
            for label, channel in (('P10', 'S2_p10'), ('MetaStack', 'S2_meta_stack')):
                base_name = f'{label}[{backbone}]'
                values = cond.pop(channel)
                evaluate_arm(base_name, S1_GATE, values)
                evaluate_arm(f'{FOCAL_GATE} × {base_name}', FOCAL_GATE, values)
                del values
            del hdn, cond

        # Strict parity verification against archived Wave B openset/summary.json
        parity = {}
        for ref_name, wb_layer in REF_SPECS:
            expected = wb_seed['layers'][wb_layer][ref_name]['metrics']
            err = max(abs(point[ref_name][k] - v) for k, v in expected.items())
            if err >= 1e-6:
                raise ValueError(f'seed-{seed} parity failed for {ref_name}: {err:.3g}')
            parity[ref_name] = float(err)
        print(f'seed-{seed} Wave B parity passed, max error {max(parity.values()):.3g}', flush=True)

        # Build paired differences for all new combos against key references
        layer_entries, shared = {}, {}
        for combo_name, _, base_name in NEW_COMBOS:
            refs = [NONPARAM_BOTH, CHAMPION, f'{FOCAL_GATE} × {CHAMPION}', base_name]
            comps = {}
            for ref in dict.fromkeys(refs):
                comps[ref], samples = paired(draws[combo_name], draws[ref], REPLICATES)
                shared.update({f'addon/{combo_name}/{ref}/{k}': v for k, v in samples.items()})
            layer_entries[combo_name] = dict(metrics=point[combo_name], paired_differences=comps)
        # Also include reference point metrics for clean table printing
        for ref_name, _ in REF_SPECS:
            layer_entries[ref_name] = dict(metrics=point[ref_name], paired_differences={})

        results[seed] = dict(
            seed=seed,
            parity_vs_wave_b=parity,
            layers={'addon': layer_entries},
            seconds=perf_counter() - seed_start,
        )
        replicate_archive[seed] = shared

    mean = summarize(results, replicate_archive)
    packet = dict(
        seeds=list(SEEDS),
        evaluator=fingerprint(Path(__file__)),
        wave_b_summary=fingerprint(OUT / 'summary.json'),
        results=results,
        mean=mean,
        seconds=perf_counter() - start,
    )
    save_json(OUT_PATH, packet)
    print(f'Wrote {OUT_PATH} in {packet["seconds"]:.1f}s', flush=True)


def main():
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()


if __name__ == '__main__':
    main()

"""Audit C10 across three frozen splits and fit C13 on independent inner CE scores."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import run_v2_stage5a_summary as stage5a
from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from run_v2_existence_probes import class_groups, data, read, sha
from run_v2_race_b import FAST_OUTPUT, SUMMARY_NAMES, locked_split, say, slice_score
from run_v2_race_b_v3 import folder_for as b_folder
from run_v2_race_c import SLICES
from run_v2_race_c_v2 import (
    OUTPUT as STAGE5B, archived_forward, checked_inner, collision_metrics, exact_macro, show, store_npz,
)
from run_v2_race_c_v3 import folder_for as c_folder, save_json
from train_inner_coldval_backbones import hash_index


OUTPUT = FAST_OUTPUT.with_name('stage5d_c_final')
SEEDS = (42, 1002, 1005)
PARENTS = ('Baseline', '+A*', '+B12', '+A*+B12')
CLASSES = 86
ALPHAS = (0., .10, .25, .5, 1., 1.5)
EPSILONS = (.01, .10, .50, 1.)
BETAS = (0., .25, .50)
IDENTITY = (0., .50, 0.)
CORRECTIONS = ('A*', 'B12', 'C10', 'C13')
TOL = 1e-10


def known_partner_counts(train, query):
    """Select the only seen endpoint, then look up its observed role counts."""
    known = drug_ids(train)
    h_seen, t_seen = query.ID1.isin(known).to_numpy(), query.ID2.isin(known).to_numpy()
    if not np.all(h_seen ^ t_seen) or not query.index.intersection(train.index).empty:
        raise ValueError('C13 requires an unseen endpoint and disjoint score rows')
    counts = np.zeros((len(query), CLASSES), dtype=np.int64)
    for mask, role in ((h_seen, 'ID1'), (t_seen, 'ID2')):
        by_drug = train.groupby([role, 'Y']).size().unstack(fill_value=0).reindex(
            columns=np.arange(CLASSES), fill_value=0)
        counts[mask] = by_drug.reindex(query.loc[mask, role], fill_value=0).to_numpy()
    return counts


def shift(counts, alpha, epsilon, beta):
    # q sums to one per partner/role. An unobserved role has uniform q and no mask bonus.
    smoothed = counts + epsilon
    z = alpha * np.log(smoothed / smoothed.sum(1, keepdims=True)) + beta * (counts > 0)
    z[counts.sum(1) == 0] = 0.
    return z


def calibrate(seed, split):
    fit, cold, _, folder, audit = checked_inner(seed, split[0], split[4])
    source = STAGE5B/'inner'/f'seed-{seed}'
    path = source/'scores.npz'
    archive = read(source/'calibration.json')
    digest = sha(path)
    if archive['provenance'] != audit or digest != archive['inner_logits_sha256']:
        raise ValueError('Stage 5B inner CE logits no longer match the validated partition')
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['row'], cold.index)
        np.testing.assert_array_equal(saved['y'], cold.Y)
        if str(saved['checkpoint_sha256']) != sha(folder/'best.pt'):
            raise ValueError('Inner logits were obtained from a different checkpoint')
        z = saved['logits'].astype(np.float64)
    if z.shape != (len(cold), CLASSES) or not np.isfinite(z).all():
        raise ValueError('Invalid inner CE scores')
    path_out = OUTPUT/'calibration'/f'seed-{seed}.json'
    path_out.parent.mkdir(parents=True, exist_ok=True)
    source_lock = dict(provenance=audit, inner_logits_sha256=digest, code_sha256=sha(Path(__file__)))
    if path_out.exists():
        saved = read(path_out)
        if saved['lock'] != source_lock:
            raise ValueError('Existing C13 calibration differs from the experiment')
        return saved
    counts = known_partner_counts(fit, cold)
    y = cold.Y.to_numpy()
    support = np.bincount(y, minlength=CLASSES)
    groups = [(c, np.flatnonzero(y == c)) for c in np.flatnonzero(support)]
    base = exact_macro(softmax(z, axis=1), y, groups, support)
    candidates = [IDENTITY, *((0., .50, beta) for beta in BETAS if beta),
                  *product(ALPHAS[1:], EPSILONS, BETAS)]
    best, best_score, grid = IDENTITY, sum(base), []
    for candidate in candidates:
        a, eps, beta = candidate
        f1, ap = base if candidate == IDENTITY else exact_macro(
            softmax(z + shift(counts, a, eps, beta), axis=1), y, groups, support)
        eligible = f1 >= base[0] - TOL and ap >= base[1] - TOL
        grid.append(dict(alpha=a, epsilon=eps, beta=beta, F1=f1, AUPR=ap,
                         delta_F1=f1-base[0], delta_AUPR=ap-base[1], eligible=eligible))
        if eligible and f1 + ap > best_score + TOL:
            best, best_score = candidate, f1 + ap
    winner = next(item for item in grid if (item['alpha'], item['epsilon'], item['beta']) == best)
    report = dict(lock=source_lock, selected=winner, grid=grid,
                  selection='Max mean inner F1 and AP with both at least identity; ties keep first candidate',
                  zero_role_support_rows=int((counts.sum(1) == 0).sum()),
                  outer_test_scores_used_for_calibration=False)
    save_json(path_out, report, identical=True)
    say(f'C13 seed {seed} locked ' + json.dumps(winner, allow_nan=False))
    return report


def references(seed, split, fingerprints, sizes):
    train, _, test = split[0]
    digest = split[4]
    accepted = read(stage5a.OUTPUT/'summary.json')['per_seed'][str(seed)]
    if accepted['split_sha256'] != digest:
        raise ValueError('A* and B12 disagree with the frozen split')
    _, p0, h0 = archived_forward(b_folder('baseline', seed), test, digest)
    _, pb, hb = archived_forward(b_folder('b12', seed), test, digest)
    chem_path = stage5a.OUTPUT/f'seed-{seed}'/'chem-knn-test.npz'
    h_chem = sha(chem_path)
    sources = accepted['source_scores_sha256']
    if (h0, hb, h_chem) != (sources['Baseline'], sources['B12'], sources['chemical_votes']):
        raise ValueError('Stage 5A archives changed')
    with np.load(chem_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['row'], test.index)
        if str(saved['split_sha256']) != digest or str(saved['train_rows_sha256']) != hash_index(train):
            raise ValueError('A* reference contains unrelated rows')
        votes, active = saved['votes'], saved['active']
    frame, _ = group_test_drugs(train, test, fingerprints, sizes)
    weight = accepted['weight']
    parent = dict(zip(PARENTS, (p0, stage5a.fuse(p0, votes, active, weight),
                              pb, stage5a.fuse(pb, votes, active, weight))))
    classes = class_groups(train)
    y = test.Y.to_numpy()
    metrics = {k: slice_score(p, y, frame, classes) for k, p in parent.items()}
    for k in PARENTS:
        prior = {'+B12': '+B*', '+A*+B12': '+A*+B*'}.get(k, k)
        for group in SLICES:
            np.testing.assert_allclose([metrics[k][group][m] for m in SUMMARY_NAMES],
                                       [accepted['models'][prior][group][m] for m in SUMMARY_NAMES],
                                       atol=1e-12, rtol=0)
    return dict(parent=parent, metrics=metrics, frame=frame, classes=classes,
                votes=votes, active=active, weight=weight,
                sources=dict(Baseline=h0, B12=hb, chemical_votes=h_chem))


def paired(arm, parent):
    result = {}
    for key in SLICES:
        a, b = arm[key], parent[key]
        if (a['rows'], a['classes']) != (b['rows'], b['classes']):
            raise ValueError('Paired metrics disagree on coverage')
        result[key] = dict(arm=a, baseline=b, delta={m: a[m]-b[m] for m in SUMMARY_NAMES})
    return result


def corrections(test, base, scores):
    y = test.Y.to_numpy()
    parent_right, arm_right = base.argmax(1) == y, scores.argmax(1) == y
    rows = test.index.to_numpy()
    return dict(corrected=rows[~parent_right & arm_right].tolist(),
                newly_wrong=rows[parent_right & ~arm_right].tolist(),
                baseline_errors=int((~parent_right).sum()))


def run_c13(seed, split, ref, calibration):
    train, _, test = split[0]
    counts = known_partner_counts(train, test)
    choice = calibration['selected']
    delta_z = shift(counts, choice['alpha'], choice['epsilon'], choice['beta'])
    active = np.ptp(delta_z, axis=1) > 0
    result, effects = {}, {}
    out = OUTPUT/'c13'/f'seed-{seed}'
    files = {}
    for i, key in enumerate(PARENTS):
        p = ref['parent'][key]
        # Adding a log prior to log probabilities is equivalent to applying it to raw logits.
        q = p.astype(np.float64).copy()
        q[active] = softmax(np.log(np.maximum(q[active], np.finfo(float).tiny)) + delta_z[active], axis=1)
        np.testing.assert_array_equal(q[~active], p[~active])
        result[key] = paired(slice_score(q, test.Y.to_numpy(), ref['frame'], ref['classes']), ref['metrics'][key])
        effects[key] = corrections(test, p, q)
        path = out/f'parent-{i}-test-scores.npz'
        store_npz(path, row=test.index.to_numpy(), y=test.Y.to_numpy(), p=q, split_sha256=split[4])
        if path.exists():
            np.testing.assert_array_equal(stage5a.load_scores(path, test), q)
        files[key] = sha(path)
    count = counts.sum(1)
    report = dict(seed=seed, split_sha256=split[4], outer_train_row_sha256=hash_index(train),
                  chosen=choice, score_hashes=files, comparisons=result, corrected_by_parent=effects,
                  train_only_partner_support=dict(active_rows=int(active.sum()),
                      median_supported_classes=float(np.median((counts > 0).sum(1))),
                      role_without_training_rows=int((count == 0).sum()),
                      true_event_unseen_rows=int((counts[np.arange(len(test)),test.Y.to_numpy()] == 0).sum())))
    save_json(out/'metrics.json', report, identical=True)
    say(f'C13 seed {seed} outer ' + json.dumps({key: v['All']['delta'] for key, v in result.items()}))
    return report


def run_c10(seed, split, ref, fingerprints):
    train, _, test = split[0]
    folder = c_folder('c10', seed)
    _, p, digest = archived_forward(folder, test, split[4])
    cfg, metrics = read(folder/'config.json'), read(folder/'metrics.json')
    if cfg['split_audit']['train_row_sha256'] != hash_index(train) or cfg['seed'] != seed:
        raise ValueError('C10 does not use same-seed outer train')
    y = test.Y.to_numpy()
    ref_frame, classes = ref['frame'], ref['classes']
    pa = stage5a.fuse(p, ref['votes'], ref['active'], ref['weight'])
    scores = {'C10': p, '+A*+C10': pa}
    comparisons = {}
    for name, probability in scores.items():
        sliced = slice_score(probability, y, ref_frame, classes)
        comparisons[name] = {key: paired(sliced, ref['metrics'][key]) for key in PARENTS}
    baseline_comparison = comparisons['C10']['Baseline']
    old = read(folder/'slice-metrics.json')['slices']
    for group in SLICES:
        np.testing.assert_allclose([baseline_comparison[group]['arm'][m] for m in SUMMARY_NAMES],
                                   [old[group]['arm'][m] for m in SUMMARY_NAMES], atol=1e-12, rtol=0)
    with np.load(folder/'reverse-test-logits.npz', allow_pickle=False) as data_file:
        np.testing.assert_array_equal(data_file['row'], test.index)
        reverse = data_file['logits']
    reverse_path = STAGE5B/'outer-inputs'/f'seed-{seed}'/'reverse-logits.npz'
    with np.load(reverse_path, allow_pickle=False) as data_file:
        np.testing.assert_array_equal(data_file['row'], test.index)
        base = b_folder('baseline', seed)
        if (str(data_file['split_sha256']) != split[4] or data_file['checkpoint_sha256'][0] != sha(base/'best.pt')):
            raise ValueError('Incorrect baseline reverse checkpoint')
        reverse0 = data_file['baseline_reverse']
    rev_frame = ref_frame.assign(cold_role=ref_frame.cold_role.map({'head': 'tail', 'tail': 'head'}))
    rv, rm = stage5a.chemical_votes(train, rev_frame, fingerprints)
    combined_p_reverse = stage5a.fuse(softmax(reverse.astype(np.float64), axis=1), rv, rm, ref['weight'])
    base_a_reverse = stage5a.fuse(softmax(reverse0.astype(np.float64), axis=1), rv, rm, ref['weight'])
    pairs = [
        ('C10', reverse, 'Baseline', reverse0),
        ('+A*+C10', combined_p_reverse, '+A*', base_a_reverse),
    ]
    collision = {}
    for name, rev, anchor, anchor_rev in pairs:
        observed = collision_metrics(scores[name], rev, y, ref_frame, classes)
        reference = collision_metrics(ref['parent'][anchor], anchor_rev, y, ref_frame, classes)
        collision[name] = {g: dict(rate=observed[g]['rate'], baseline_rate=reference[g]['rate'],
                                  delta=observed[g]['rate']-reference[g]['rate'], rows=observed[g]['rows'])
                           for g in SLICES}
    out = OUTPUT/'c10'/f'seed-{seed}'
    path = out/'a-preview-scores.npz'
    store_npz(path, row=test.index.to_numpy(), y=y, p=pa, reverse_p=combined_p_reverse, split_sha256=split[4])
    return dict(seed=seed, split_sha256=split[4], scores_sha256=digest, a_preview_sha256=sha(path),
                training=metrics, comparisons=comparisons, reverse_collision=collision,
                corrections=corrections(test, ref['parent']['Baseline'], p))


def matrix(sets):
    def cell(a, b):
        shared = len(a & b)
        union = len(a | b)
        return dict(intersection=shared, union=union, jaccard=shared/union if union else None)
    return {a: {b: cell(sets[a], sets[b]) for b in CORRECTIONS} for a in CORRECTIONS}


def summarize(values):
    return {
        group: {side: {metric: stage5a.mean_sd([value[group][side][metric] for value in values])
                       for metric in SUMMARY_NAMES}
                for side in ('arm', 'baseline', 'delta')}
        for group in SLICES
    }


def dual(scores, parent):
    return [seed for seed in SEEDS if all(scores[seed][parent]['All']['delta'][m] > TOL for m in ('F1', 'AUPR'))]


def verify_protected():
    lock_path = OUTPUT/'c10-seed-42-lock.json'
    lock = json.loads(lock_path.read_text(encoding='utf-8-sig'))
    folder = c_folder('c10', 42).resolve()
    files = {Path(item['Path']).resolve(): item['Hash'].lower() for item in lock}
    if (set(files) != {p.resolve() for p in folder.iterdir() if p.is_file()}
            or any(sha(path) != digest for path, digest in files.items())):
        raise ValueError('The completed C10 seed-42 archive has changed')
    return {str(path): digest for path, digest in files.items()}


def combined_report(locks, c13_reports, refs, fingerprints):
    per_seed, c10_scores, c13_scores = {}, {}, {}
    pooled = {key: set() for key in CORRECTIONS}
    for seed in SEEDS:
        locked, ref = locks[seed], refs[seed]
        test = locked[0][2]
        c10 = run_c10(seed, locked, ref, fingerprints)
        c13 = c13_reports[seed]
        c10_scores[seed], c13_scores[seed] = c10['comparisons'], c13['comparisons']
        base, a, b, _ = (ref['parent'][key] for key in PARENTS)
        changes = {'A*': corrections(test, base, a), 'B12': corrections(test, base, b),
                   'C10': c10['corrections'], 'C13': c13['corrected_by_parent']['Baseline']}
        sets = {key: set(value['corrected']) for key, value in changes.items()}
        for key, value in sets.items():
            pooled[key].update((seed, row) for row in value)
        per_seed[seed] = dict(seed=seed, anchors=ref['metrics'], source_hashes=ref['sources'],
                              c10=c10, c13=c13, changes=changes, jaccard=matrix(sets))
    aggregate = {
        'C10': {name: {k: summarize([c10_scores[s][name][k] for s in SEEDS]) for k in PARENTS}
                for name in ('C10', '+A*+C10')},
        'C13': {k: summarize([c13_scores[s][k] for s in SEEDS]) for k in PARENTS},
    }
    c10_plain = dual({s: c10_scores[s]['C10'] for s in SEEDS}, 'Baseline')
    c10_a = dual({s: c10_scores[s]['+A*+C10'] for s in SEEDS}, '+A*')
    c13_dual = {k: dual(c13_scores, k) for k in PARENTS}
    verdict = dict(
        C10=dict(status='晋级' if c10_plain == list(SEEDS) else '淘汰', standalone_dual_seeds=c10_plain,
                 dual_seeds_above_A=c10_a),
        C13=dict(status='晋级' if c13_dual['Baseline'] == c13_dual['+A*+B12'] == list(SEEDS) else '淘汰',
                 dual_seeds_by_parent=c13_dual))
    jaccard = dict(pooled_seed_row=matrix(pooled), mean_sd={
        a: {b: stage5a.mean_sd([per_seed[seed]['jaccard'][a][b]['jaccard'] for seed in SEEDS])
            for b in CORRECTIONS} for a in CORRECTIONS})
    collision = {}
    for model in ('C10', '+A*+C10'):
        collision[model] = {
            group: {k: stage5a.mean_sd([per_seed[s]['c10']['reverse_collision'][model][group][k] for s in SEEDS])
                    for k in ('rate', 'baseline_rate', 'delta')} for group in SLICES}
    return dict(seeds=list(SEEDS), rules=dict(C10='3/3 outer paired F1/AP gain on Baseline',
                           C13='3/3 paired F1/AP gain on both Baseline and A*+B12'),
                protected_c10_seed_42=verify_protected(), per_seed={str(k): v for k, v in per_seed.items()},
                inner_calibrations_sha256={str(seed): sha(OUTPUT/'calibration'/f'seed-{seed}.json') for seed in SEEDS},
                aggregate=aggregate, reverse_collision=collision, jaccard=jaccard, verdict=verdict)


def render(report):
    aggregate = report['aggregate']
    verdict = report['verdict']

    def row(values):
        return '| ' + ' | '.join(map(str, values)) + ' |'

    def metricrow(name, target, v, pooled=False):
        def pct(value, signed=False):
            return show(value, signed) if pooled else format(100 * value, '+.2f' if signed else '.2f')
        return row([name, target, *(pct(v['arm'][m]) for m in SUMMARY_NAMES),
                    *(pct(v['delta'][m], True) for m in SUMMARY_NAMES)])

    fields = ['配置', '对照', 'F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall']
    lines = ['# 阶段 5D · C10 三种子复验与 C13 搭档容许先验', '',
             '各差值以百分点计，± 为样本标准差。C10 使用阶段 5C 模型与相同预算。'
             ' C10 对 B12 及 A*+B12 的数字为同测试行的横向比较。'
             ' C13 将同种子内层锁定的参数直接用于四种外层配置的最终概率。', '',
             '## 三种子配对总览', '', row(fields), row(['---']*len(fields))]
    for name, candidates in aggregate['C10'].items():
        lines.extend(metricrow(name, parent, values['All'], True) for parent, values in candidates.items())
    for parent, values in aggregate['C13'].items():
        lines.append(metricrow(parent + '+C13', parent, values['All'], True))
    lines.extend(['', '## 逐种子外层比较', ''])
    for seed, report_seed in report['per_seed'].items():
        selected = report_seed['c13']['chosen']
        lines.extend([f'### Seed {seed}', '',
                      f"C13 内层锁定 α={selected['alpha']}, ε={selected['epsilon']}, β={selected['beta']}。", '',
                      row(fields), row(['---']*len(fields))])
        for name, candidates in report_seed['c10']['comparisons'].items():
            lines.extend(metricrow(name, parent, values['All']) for parent, values in candidates.items())
        for parent, values in report_seed['c13']['comparisons'].items():
            lines.append(metricrow(parent + '+C13', parent, values['All']))
    lines.extend(['', '## 九切片配对汇总', '',
                  row(['配置', '对照 / 切片', *fields[2:]]), row(['---']*len(fields))])
    for name, key in (('C10', 'Baseline'), ('+A*+C10', '+A*')):
        lines.extend(metricrow(name, f'{key} / {group}', aggregate['C10'][name][key][group], True)
                     for group in SLICES)
    for parent in PARENTS:
        lines.extend(metricrow(parent + '+C13', f'{parent} / {group}', aggregate['C13'][parent][group], True)
                     for group in SLICES)
    lines.extend(['', '## C10 反向碰撞率', '',
                  row(['配置', '切片', '碰撞 %', '对照 %', 'Δ pp']), row(['---']*5)])
    for name, groups in report['reverse_collision'].items():
        lines.extend(row([name, group, show(cell['rate']), show(cell['baseline_rate']), show(cell['delta'], True)])
                     for group, cell in groups.items())
    lines.extend(['', '## 纠错样本 Jaccard', '',
                  '纠错定义为 baseline_fast 预测错误且该方案预测正确。合并矩阵以种子和行号为键。'])
    matrices = {f'Seed {s}': report['per_seed'][str(s)]['jaccard'] for s in SEEDS}
    matrices['合并三种子'] = report['jaccard']['pooled_seed_row']
    for name, cells in matrices.items():
        lines.extend(['', f'### {name}', '', row(['方案', *CORRECTIONS]), row(['---']*(len(CORRECTIONS)+1))])
        lines.extend(row([a, *[f"{cells[a][b]['jaccard']:.3f}" if cells[a][b]['jaccard'] is not None else '—'
                               for b in CORRECTIONS]]) for a in CORRECTIONS)
    c10, c13 = verdict['C10'], verdict['C13']
    lines.extend(['', '## 裁决', '',
                  f"- **C10 {c10['status']}**。单加双升种子 {c10['standalone_dual_seeds']}，"
                  f"相对 A* 双升种子 {c10['dual_seeds_above_A']}。",
                  f"- **C13 {c13['status']}**。单加双升种子 {c13['dual_seeds_by_parent']['Baseline']}，"
                  f"相对 A*+B12 双升种子 {c13['dual_seeds_by_parent']['+A*+B12']}。"])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--c13-only', action='store_true', help='Fit and score C13 without waiting for C10 training')
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        rows, _, split_fn, _ = data()
        locks = {seed: locked_split(rows, split_fn, seed) for seed in SEEDS}
        calibration = {seed: calibrate(seed, locks[seed]) for seed in SEEDS}
        fingerprints, sizes = chemistry(drug_ids(rows))
        refs, c13 = {}, {}
        for seed in SEEDS:
            refs[seed] = references(seed, locks[seed], fingerprints, sizes)
            c13[seed] = run_c13(seed, locks[seed], refs[seed], calibration[seed])
        if args.c13_only:
            return
        report = combined_report(locks, c13, refs, fingerprints)
        save_json(OUTPUT/'summary.json', report)
        pending = OUTPUT/'summary.pending.md'
        pending.write_text(render(report), encoding='utf-8')
        pending.replace(OUTPUT/'summary.md')
        say(f'Stage 5D complete {OUTPUT}')


if __name__ == '__main__':
    main()

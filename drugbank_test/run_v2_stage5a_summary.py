"""Stage 5A paired three-seed component evaluation and fast-run coordinator."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from rdkit import DataStructs
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

import run_v2_race_b_v3 as runner
import run_v2_race_b as race_b
import run_v2_race_c as race_c
from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from audit_p83_label_transfer import K, neighbor_weights, partner_index
from audit_p84_fusion import fuse
from p10_neighbor_votes import top_weights
from run_v2_existence_probes import class_groups, data, read, sha, write
from run_v2_race_b import FAST_OUTPUT, SUMMARY_NAMES, locked_split, say, slice_score
from train_inner_coldval_backbones import hash_index, make_inner_split

ARCHIVE = FAST_OUTPUT.parents[1]
OUTPUT = FAST_OUTPUT.with_name('stage5a_three_seed')
P8 = ARCHIVE / 'p8-mechanism' / 'fusion-confirmation' / 'protocol.json'
SEEDS = (42, 1002, 1005)
SOURCE_ARMS = ('baseline', 'b12', 'c2')
MODELS = ('Baseline', '+A*', '+B*', '+C*', '+A*+B*', '+A*+C*')
SINGLES = ('+A*', '+B*', '+C*')
PARENTS = {'+A*+B*': '+B*', '+A*+C*': '+C*'}
STATS = ('F1', 'AUPR', 'macro_recall')
PREVIOUS = [('baseline', 42), ('baseline', 1002), ('b12', 42), ('c2', 42)]
FILES = ('config.json', 'split.json', 'best.pt', 'metrics.json',
         'test-scores.npz', 'validation-scores.npz', 'slice-metrics.json')


def fingerprint_paths(paths):
    return {str(path): sha(path) for path in paths}


def history_lock():
    paths = [runner.folder_for(arm, seed) / name for arm, seed in PREVIOUS for name in FILES]
    path = OUTPUT / 'completed-input-lock.json'
    if path.exists():
        locked = read(path)
        if set(locked) != {str(p) for p in paths}:
            raise ValueError('Stage 5A completed-input manifest differs')
        for p in paths:
            if sha(p) != locked[str(p)]:
                raise ValueError(f'Prior completed file changed: {p}')
    else:
        write(path, fingerprint_paths(paths))


def load_scores(path, frame):
    with np.load(path, allow_pickle=False) as file:
        np.testing.assert_array_equal(file['row'], frame.index)
        np.testing.assert_array_equal(file['y'], frame.Y)
        p = file['p']
    if p.shape != (len(frame), 86) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError(f'Invalid stored probabilities: {path}')
    np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=2e-6)
    return p


def chemical_votes(train, frame, fps):
    """Use P8.3/P8.4 chemical top-K votes on the exact known partner and queried role."""
    reference = sorted(drug_ids(train))
    cold = sorted(frame.drug.unique())
    if set(reference).intersection(cold) or not set(frame.partner).issubset(reference):
        raise ValueError('Chemical retriever requires exactly one cold endpoint')
    targets = {drug: idx for idx, drug in enumerate(cold)}
    known_fps = [fps[drug] for drug in reference]
    similarity = np.asarray([DataStructs.BulkTanimotoSimilarity(fps[d], known_fps) for d in cold])
    index = partner_index(train, reference)
    query = frame.drug.map(targets).to_numpy()
    votes = np.zeros((len(frame), 86), dtype=np.float64)
    active = np.zeros(len(frame), dtype=bool)
    checks = 0
    for key, rows in frame.groupby(['partner', 'cold_role'], sort=False).indices.items():
        if key not in index:
            continue
        candidates, distributions = index[key]
        scores = similarity[np.ix_(query[rows], candidates)]
        weights = top_weights(scores)
        votes[rows] = weights @ distributions
        active[rows] = (weights > 0).any(1)
        if checks < 32:
            np.testing.assert_allclose(weights[0], neighbor_weights(scores[0], scores[0] > 0),
                                       rtol=0, atol=1e-12)
            checks += 1
    np.testing.assert_allclose(votes.sum(1), active, rtol=0, atol=1e-12)
    return votes, active


def inner_ce_root(seed):
    directory = (ARCHIVE / 'metastack-long-tail-three-seeds' / 'inner-backbones'
                 if seed == 42 else ARCHIVE / 'ce-refit' / 'inner')
    return directory / f'seed-{seed}' / 'ce'


def fit_weight(seed, parts, outer_digest, fps, sizes, grid):
    train, warm, test = parts
    fit, val_warm, val_cold, audit = make_inner_split(train, warm, test, seed)
    folder = inner_ce_root(seed)
    archived = read(folder / 'inner-split.json')
    if (any(archived[key] != value for key, value in audit.items())
            or archived['outer_split_lock']['sha256'] != outer_digest):
        raise ValueError(f'Seed {seed} inner CE archive has a different split')
    loss = read(folder / 'training-loss.json')
    metrics = read(folder / 'metrics.json')
    if loss['name'] != 'ce' or metrics['loss'] != 'ce' or metrics['seed'] != seed:
        raise ValueError('Expected the same-seed CE inner model')
    fit_drugs = drug_ids(fit)
    held = set(audit['inner_cold_drugs'])
    outer_cold = drug_ids(test) - drug_ids(train)
    if (held & (fit_drugs | drug_ids(val_warm)) or
            outer_cold & (fit_drugs | drug_ids(val_warm) | drug_ids(val_cold))
            or not set(val_cold.index).issubset(train.index)
            or set(val_cold.index) & (set(test.index) | set(fit.index))):
        raise ValueError('Calibration partition leaks a cold drug or test label')
    scores_path = folder / 'inner-cold-val-scores.npz'
    p = load_scores(scores_path, val_cold)
    h_seen, t_seen = val_cold.ID1.isin(fit_drugs), val_cold.ID2.isin(fit_drugs)
    keep = (h_seen & val_cold.ID2.isin(held)) | (t_seen & val_cold.ID1.isin(held))
    eligible = val_cold.loc[keep]
    frame, _ = group_test_drugs(fit, eligible, fps, sizes)
    v, active = chemical_votes(fit, frame, fps)
    g3 = frame.group.eq('G3').to_numpy()
    if not g3.any():
        raise ValueError(f'Seed {seed} inner calibration has no G3')
    y = eligible.Y.to_numpy()[g3]
    base = p[keep.to_numpy()][g3]
    values = [float(f1_score(y, fuse(base, v[g3], active[g3], w).argmax(1),
                             labels=np.unique(y), average='macro', zero_division=0)) for w in grid]
    choice = int(np.argmax(values))
    return dict(seed=seed, outer_split_sha256=outer_digest, weight=grid[choice],
                metric='G3 observed-event Macro-F1; ties choose smallest weight',
                grid=grid, grid_scores=values, fit_rows=len(fit), calibration_rows=len(eligible),
                eligible_g3_rows=int(g3.sum()), usable_g3_rows=int((g3 & active).sum()),
                omitted_unseen_partners=int((~keep).sum()), calibration_row_sha256=hash_index(eligible),
                inner_split_audit=audit,
                inner_ce_sources=fingerprint_paths(folder / name for name in
                    ('inner-split.json', 'training-loss.json', 'metrics.json', 'best.pt', 'inner-cold-val-scores.npz')),
                inner_held_train_overlap=0, outer_cold_overlap=0, outer_test_evaluation_used_for_weight=False)


def calibrate(locks, fps, sizes):
    path = OUTPUT / 'a-calibration.json'
    protocol = read(P8)
    if protocol['retrieval']['k'] != K:
        raise ValueError('Archived P8.4 K differs from the implementation')
    grid = protocol['fusion']['grid']
    if grid != sorted(set(grid)):
        raise ValueError('Expected an ascending P8.4 fusion grid')
    if path.exists():
        report = read(path)
        if report['p84_protocol_sha256'] != sha(P8):
            raise ValueError('A* calibration refers to a different P8.4 protocol')
        for seed in SEEDS:
            record = report['seeds'][str(seed)]
            if record['outer_split_sha256'] != locks[seed][4] or any(
                    sha(Path(p)) != digest for p, digest in record['inner_ce_sources'].items()):
                raise ValueError(f'A* seed {seed} calibration provenance differs')
        return report
    records = {}
    for seed in SEEDS:
        parts, _, _, _, digest = locks[seed]
        fit = fit_weight(seed, parts, digest, fps, sizes, grid)
        records[str(seed)] = fit
        say(f"A* seed {seed} inner-cold-val weight {fit['weight']:.2f}, G3 n={fit['eligible_g3_rows']:,}, "
            f"inner Macro-F1 {fit['grid_scores'][grid.index(fit['weight'])]:.4f}")
    report = dict(method='P8.4 C chemical-only branch with masked convex probability fusion',
                  channel='Morgan radius-2 2048 chiral Tanimoto / same partner / same event direction',
                  k=K, fallback='unchanged backbone probabilities',
                  p84_protocol=str(P8), p84_protocol_sha256=sha(P8), seeds=records)
    write(path, report)
    return report


def cache_chemical(seed, test, frame, train, fps, digest):
    out = OUTPUT / f'seed-{seed}'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'chem-knn-test.npz'
    if not path.exists():
        v, active = chemical_votes(train, frame, fps)
        tmp = out / 'chem-knn-test.pending.npz'
        np.savez_compressed(tmp, row=test.index.to_numpy(), votes=v, active=active, split_sha256=digest,
                            train_rows_sha256=hash_index(train), k=K)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as data_file:
        np.testing.assert_array_equal(data_file['row'], test.index)
        if (str(data_file['split_sha256']) != digest or str(data_file['train_rows_sha256']) != hash_index(train)
                or int(data_file['k']) != K):
            raise ValueError('A* chemical cache belongs to a different reference set')
        v, active = data_file['votes'], data_file['active']
    np.testing.assert_allclose(v.sum(1), active, rtol=0, atol=1e-12)
    return v, active, sha(path)


def read_arm(arm, seed, parts, anchor, digest):
    out = runner.folder_for(arm, seed)
    cfg, m, sliced = (read(out / name) for name in ('config.json', 'metrics.json', 'slice-metrics.json'))
    if (cfg['seed'] != seed or cfg['split_sha256'] != digest or sha(out / 'split.json') != digest
            or cfg['protocol'] != 'fast' or sliced['archived_scores_sha256'] != anchor['files_sha256']['test-scores.npz']
            or any(cfg[k] != v for k, v in race_b.FAST_BUDGET.items())):
        raise ValueError(f'{arm} seed {seed} not paired with baseline_fast')
    if arm == 'b12':
        audit = read(out / 'target-audit.json')
        known = sorted(drug_ids(parts[0]))
        if (audit['fit_drug_ids'] != known or audit['fit_drugs_sha256'] != runner.ids_hash(known)
                or audit['fit_cold_drug_overlap'] != 0 or audit['heldout_only_targets_in_vocabulary'] != 0):
            raise ValueError(f'B12 seed {seed} target transform is not tied to its outer train')
    if arm == 'c2' and (cfg['train_statistics']['row_index_sha256'] != hash_index(parts[0])
                        or cfg['objective_settings']['prior_tau'] != .25):
        raise ValueError(f'C2 seed {seed} train statistics or loss differs')
    file = out / 'test-scores.npz'
    return load_scores(file, parts[2]), m, sliced['slices'], sha(file)


def overlap(sets):
    counts = {}
    for a in SINGLES:
        counts[a] = {}
        for b in SINGLES:
            n, u = len(sets[a] & sets[b]), len(sets[a] | sets[b])
            counts[a][b] = dict(intersection=n, union=u, jaccard=n/u if u else None)
    return counts


def score_seed(seed, locked, fps, sizes, calibration):
    parts, audit, _, _, digest = locked
    train, _, test = parts
    anchor = runner.checked_anchor(seed, parts, audit, digest)
    frame, _ = group_test_drugs(train, test, fps, sizes)
    p0, source0, old0, hash0 = read_arm('baseline', seed, parts, anchor, digest)
    pb, sourceb, oldb, hashb = read_arm('b12', seed, parts, anchor, digest)
    pc, sourcec, oldc, hashc = read_arm('c2', seed, parts, anchor, digest)
    vote, active, vote_hash = cache_chemical(seed, test, frame, train, fps, digest)
    w = calibration['seeds'][str(seed)]['weight']
    y = test.Y.to_numpy()
    classes = class_groups(train)
    fused = {name: fuse(p, vote, active, w) for name, p in zip(('+A*', '+A*+B*', '+A*+C*'), (p0, pb, pc))}
    for orig, name in zip((p0, pb, pc), fused):
        np.testing.assert_array_equal(fused[name][~active], orig[~active])
        np.testing.assert_allclose(fused[name].sum(1), 1, rtol=0, atol=2e-6)
    probabilities = dict(zip(('Baseline', '+B*', '+C*'), (p0, pb, pc)))
    probabilities.update(fused)
    results = {name: slice_score(probabilities[name], y, frame, classes) for name in MODELS}
    for name, old in [('Baseline', old0), ('+B*', oldb), ('+C*', oldc)]:
        for group, cell in results[name].items():
            np.testing.assert_allclose([cell[k] for k in STATS], [old[group]['arm'][k] for k in STATS],
                                       rtol=0, atol=1e-12)
    errors = p0.argmax(1) != y
    corr = {name: set(test.index[errors & (probabilities[name].argmax(1) == y)].tolist()) for name in SINGLES}
    harm = {name: int((~errors & (probabilities[name].argmax(1) != y)).sum()) for name in SINGLES}
    report = dict(seed=seed, split_sha256=digest, weight=w, test_rows=len(test),
                  source_scores_sha256=dict(Baseline=hash0, B12=hashb, C2=hashc, chemical_votes=vote_hash),
                  source_selected_epochs=dict(Baseline=source0['best_epoch'], B12=sourceb['best_epoch'], C2=sourcec['best_epoch']),
                  chemical_active_rows=int(active.sum()), chemical_backbone_fallback_rows=int((~active).sum()),
                  baseline_errors=int(errors.sum()), corrected_rows={name: sorted(ids) for name, ids in corr.items()},
                  newly_wrong=harm, correction_jaccard=overlap(corr), models=results,
                  b12_missing_target=read(runner.folder_for('b12', seed) / 'missing-target-slices.json'))
    return report


def mean_sd(values):
    x = np.asarray([v for v in values if v is not None], dtype=np.float64)
    return dict(n=len(x), mean=float(x.mean()) if len(x) else None,
                std=float(x.std(ddof=1)) if len(x) > 1 else None)


def summarize_stats(reports):
    result = {}
    for name in MODELS:
        result[name] = {}
        for group in race_c.SLICES:
            values = [seed['models'][name][group] for seed in reports]
            paired = [seed['models']['Baseline'][group] for seed in reports]
            entry = dict(metrics={k: mean_sd([v[k] for v in values]) for k in STATS},
                         delta={k: mean_sd([v[k]-b[k] for v, b in zip(values, paired)]) for k in STATS})
            if name in PARENTS:
                parent = [seed['models'][PARENTS[name]][group] for seed in reports]
                entry['delta_on_parent'] = {k: mean_sd([v[k]-b[k] for v,b in zip(values,parent)]) for k in STATS}
            result[name][group] = entry
    return result


def summarize_missing(reports):
    results = {}
    for group in ('All', 'G1', 'G2', 'G3'):
        results[group] = {}
        for state in ('annotated', 'missing', 'usable', 'fallback'):
            rows = [seed['b12_missing_target']['slices'][group][state] for seed in reports]
            results[group][state] = dict(
                rows_by_seed={str(seed['seed']): item['arm']['rows'] for seed,item in zip(reports,rows)},
                cold_drugs_by_seed={str(seed['seed']): item['arm']['cold_drugs'] for seed,item in zip(reports,rows)},
                metrics={name: {m: mean_sd([r[name][m] for r in rows]) for m in STATS}
                         for name in ('arm', 'baseline', 'delta')})
    return results


def render_summary(reports, scores, missing, pooled, calibration):
    lines = ['# 阶段 5A · 三种子分层配对验收', '',
             '每颗种子使用自己的归档外层单冷切分和 fast 基线。Δ 使用同种子同一测试行，单位为百分点。'
             '统计量为三个种子等权均值和样本标准差。', '',
             'A* 使用 P8.4 的纯化学 C 分支。每个 seed 只在该 seed 的归档内层 CE 冷验证分数上选标量权重，'
             '以 G3 Macro-F1 为目标，平局取较小权重。组合沿用同种子的同一权重。没有可用邻居时维持原分类器分数。',
             'A* 不读取靶点注释。A* 与 B12 共用 Morgan 结构信息，A* 与 C2 都使用外层训练记录，'
             '纠错 Jaccard 用来量化重叠。', '',
             '## A* 校准与外层检索覆盖', '']
    rows = []
    for seed in reports:
        fit = calibration['seeds'][str(seed['seed'])]
        rows.append((seed['seed'], f"{seed['weight']:.2f}", fit['calibration_rows'], fit['eligible_g3_rows'],
                     f"{100*max(fit['grid_scores']):.2f}", seed['chemical_active_rows'], seed['test_rows']))
    race_c.table(lines, ['Seed', 'λ', '内层校准行', '内层 G3 行', '内层 G3 F1 %', '外层可检索行', '外层测试行'], rows)
    lines.extend(['', '## 全量逐种子', ''])
    rows = []
    for seed in reports:
        base = seed['models']['Baseline']['All']
        for name in MODELS:
            point = seed['models'][name]['All']
            rows.append((seed['seed'], name, *(race_c.rate(point[k]) for k in STATS),
                         *(race_c.rate(point[k]-base[k], True) for k in STATS)))
    race_c.table(lines, ['Seed', '模型', 'F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall'], rows)

    def view(stat, signed=False):
        if stat['mean'] is None:
            return '—'
        v = race_c.rate(stat['mean'], signed)
        return v + (' ± ' + race_c.rate(stat['std']) if stat['std'] is not None else '')

    lines.extend(['', '## 九切片均值 ± 标准差', ''])
    rows = []
    for group in race_c.SLICES:
        for name in MODELS:
            point = scores[name][group]
            rows.append((group, name, *(view(point['metrics'][k]) for k in STATS),
                         *(view(point['delta'][k], True) for k in STATS)))
    race_c.table(lines, ['切片', '模型', 'F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall'], rows)
    lines.extend(['', '## 先导组合对单路的增量', ''])
    race_c.table(lines, ['组合', '对照', '切片', 'ΔF1 pp', 'ΔAP pp', 'ΔRecall pp'],
                 [(name, parent, group, *(view(scores[name][group]['delta_on_parent'][k], True) for k in STATS))
                  for name,parent in PARENTS.items() for group in race_c.SLICES])
    lines.extend(['', '## B12 按冷药靶点状态分层', '',
                  '注释与缺失指原始冷药靶点注释。可用与回退以该种子训练词表的投影为准。'
                  '缺靶点冷药的已知搭档仍可有靶点输入。', ''])
    rows = []
    for seed in reports:
        coverage = seed['b12_missing_target']['coverage']
        rows.append((seed['seed'], coverage['drugs'], coverage['annotated'], coverage['usable'],
                     coverage['drugs']-coverage['annotated'], coverage['drugs']-coverage['usable']))
    race_c.table(lines, ['Seed', '冷药', '有注释', '可用', '缺注释', '回退'], rows)
    lines.append('')
    race_c.table(lines, ['Seed', '切片', '状态', '冷药数', '行数', 'F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall'],
                 [(seed['seed'], group, state, cell['arm']['cold_drugs'], cell['arm']['rows'],
                   *(race_c.rate(cell['arm'][k]) for k in STATS),
                   *(race_c.rate(cell['delta'][k],True) for k in STATS))
                  for seed in reports for group, members in seed['b12_missing_target']['slices'].items()
                  for state, cell in members.items() if state in ('annotated', 'missing')])
    lines.append('')
    race_c.table(lines, ['切片', '状态', 'F1 %', 'AP %', 'Recall %', 'ΔF1', 'ΔAP', 'ΔRecall'],
                 [(group, state, *(view(cell['metrics']['arm'][k]) for k in STATS),
                   *(view(cell['metrics']['delta'][k],True) for k in STATS))
                  for group, members in missing.items() for state, cell in members.items()])
    lines.extend(['', '## 纠错重叠', '',
                  '集合成员为 baseline_fast 预测错误且单路改对的测试行。'
                  'Jaccard 为交集除以并集。汇总按 (seed, row) 区分重复出现的记录。', ''])
    panels = [(str(seed['seed']), seed['correction_jaccard']) for seed in reports] + [('汇总', pooled)]
    for title, matrix in panels:
        lines.extend([f'### {title}', ''])
        race_c.table(lines, ['模型', *SINGLES],
                     [(a, *[(f"{matrix[a][b]['jaccard']:.4f} ({matrix[a][b]['intersection']}/{matrix[a][b]['union']})"
                             if matrix[a][b]['jaccard'] is not None else '—') for b in SINGLES]) for a in SINGLES])
        lines.append('')
    race_c.table(lines, ['Seed', '基线错行', 'A* 改对 / 改错', 'B* 改对 / 改错', 'C* 改对 / 改错'],
                 [(seed['seed'], seed['baseline_errors'],
                   *[f"{len(seed['corrected_rows'][arm])} / {seed['newly_wrong'][arm]}" for arm in SINGLES])
                  for seed in reports])
    return lines


def summarize_all(locks, fps, sizes, calibration):
    reports = [score_seed(seed, locks[seed], fps, sizes, calibration) for seed in SEEDS]
    combined = {arm: {(entry['seed'], row) for entry in reports for row in entry['corrected_rows'][arm]}
                for arm in SINGLES}
    pooled = overlap(combined)
    stats = summarize_stats(reports)
    missing = summarize_missing(reports)
    report = dict(seeds=SEEDS, reference='baseline_fast', fusion_calibration=calibration,
                  per_seed={str(entry['seed']): entry for entry in reports}, paired=stats,
                  b12_missing_target_paired=missing, correction_jaccard_pooled=pooled)
    lines = render_summary(reports, stats, missing, pooled, calibration)
    runner.finish_reports(OUTPUT, 'summary', lines, report)
    for name in MODELS:
        point = stats[name]['All']
        say(name + ' three-seed ' + json.dumps(point, allow_nan=False))


def complete_training(rows, collate, split_fn, compute, locks):
    jobs = [('baseline', 1005), ('c2', 1002), ('c2', 1005), ('b12', 1002), ('b12', 1005)]
    for arm, seed in jobs:
        folder = runner.folder_for(arm, seed)
        if (folder / 'metrics.json').exists():
            say(f'{arm} seed {seed} complete in archive')
            continue
        if arm == 'baseline':
            race_b.run(arm, seed, rows, collate, split_fn, compute,
                       resume=(folder / 'config.json').exists(), protocol='fast')
        else:
            parts, audit, _, split_bytes, digest = locks[seed]
            anchor = runner.checked_anchor(seed, parts, audit, digest)
            assets = runner.Assets(parts, collate)
            runner.run_arm(arm, seed, parts, assets, collate, compute, anchor, digest, split_bytes)
    runner.c_report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--calibrate-only', action='store_true')
    mode.add_argument('--summary-only', action='store_true')
    mode.add_argument('--run-all', action='store_true')
    args = parser.parse_args()
    if args.run_all:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error('Stage 5A training needs native CUDA BF16')
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        history_lock()
        rows, collate, split_fn, compute = data()
        locks = {seed: locked_split(rows, split_fn, seed) for seed in SEEDS}
        fps, sizes = chemistry(drug_ids(rows))
        calibration = calibrate(locks, fps, sizes)
        if args.calibrate_only:
            return
        if args.run_all:
            complete_training(rows, collate, split_fn, compute, locks)
        history_lock()
        summarize_all(locks, fps, sizes, calibration)


if __name__ == '__main__':
    main()

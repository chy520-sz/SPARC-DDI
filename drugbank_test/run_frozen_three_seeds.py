"""Run the locked DrugBank-86 comparison serially on one GPU."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from filelock import FileLock


CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
OUTPUT = ROOT / 'save/ddi86/frozen-three-seeds'
SEEDS = (42, 1002, 1005)
ARMS = ('HDN', 'P8.4', 'P10', 'RISE-B1', 'CSK-C0')
METRICS = ('F1', 'AUPR', 'AUC', 'Accuracy', 'Precision')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pending.replace(path)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run_stage(job, state, key, executable, script, arguments, complete):
    if complete():
        state[key] = {'state': 'complete'}
        save(job / 'progress.json', state)
        return
    command = [str(executable), '-B', '-u', str(script), *map(str, arguments)]
    env = dict(os.environ, PYTHONUTF8='1')
    with (job / f'{key}.log').open('a', encoding='utf-8') as log:
        print(subprocess.list2cmdline(command), file=log, flush=True)
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
        state[key] = {'state': 'running', 'pid': process.pid}
        save(job / 'progress.json', state)
        code = process.wait()
    state[key] = {'state': 'complete' if code == 0 and complete() else 'failed', 'exit_code': code}
    save(job / 'progress.json', state)
    if state[key]['state'] == 'failed':
        raise RuntimeError(f'{key} failed for {job.name}. See {job / (key + ".log")}.')


def completed_hdn(job, seed):
    matches = [folder for folder in (job / 'hdn').glob('run-*')
               if (folder / f'seed-{seed}/metrics.json').exists()]
    if len(matches) > 1:
        raise ValueError(f'Multiple finalized HDN runs for seed {seed}')
    return matches[0] if matches else None


def archive_ready(folder):
    return (folder / 'metrics.json').is_file() and (folder / 'test-scores.npz').is_file()


def run_seed(out, audit, seed, rise_python):
    job = out / f'seed-{seed}'
    job.mkdir(exist_ok=True)
    state_path = job / 'progress.json'
    state = read(state_path) if state_path.exists() else {}
    split_lock = audit / f'seed-{seed}/split.json'
    run_stage(job, state, 'hdn', sys.executable, CODE / 'train_ddi86.py', [
        '--device', 'cuda', '--seeds', seed, '--epochs', 50, '--patience', 10,
        '--batch-size', 128, '--lr', 0.001, '--weight-decay', 0.0005, '--training-loss', 'ce',
        '--save-scores', '--output-dir', job / 'hdn',
    ], lambda: completed_hdn(job, seed))
    hdn = completed_hdn(job, seed)
    if read(hdn / f'seed-{seed}/split.json') != read(split_lock):
        raise ValueError(f'HDN split differs from audit for seed {seed}')
    hdn_arms, rise = job / 'hdn-arms', job / 'rise-b1'
    run_stage(job, state, 'hdn-arms', sys.executable, CODE / 'evaluate_frozen_three_seed_hdn_arms.py', [
        '--hdn-run', hdn, '--seed', seed, '--out', hdn_arms,
    ], lambda: archive_ready(hdn_arms))
    run_stage(job, state, 'rise-b1', rise_python, CODE / 'train_frozen_rise_b1.py', [
        '--seed', seed, '--out', rise, '--split-lock', split_lock,
    ], lambda: archive_ready(rise))
    return summarize_seed(hdn_arms, rise, split_lock)


def summarize_seed(hdn_arms, rise, split_lock):
    import numpy as np

    audit = read(split_lock)
    hdn_path, rise_path = (folder / 'test-scores.npz' for folder in (hdn_arms, rise))
    with np.load(hdn_path) as hdn, np.load(rise_path) as other:
        for key in ('row', 'y', 'head', 'tail'):
            np.testing.assert_array_equal(hdn[key], other[key])
        rows = hdn['row']
        if (len(rows) != audit['split_sizes']['test']
                or hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest() != audit['row_index_sha256']['test']):
            raise ValueError(f'Test predictions differ from split lock {split_lock}')
        np.testing.assert_array_equal(hdn['P10'], hdn['CSK-C0'])
        for arm in ARMS:
            scores = other[arm] if arm == 'RISE-B1' else hdn[arm]
            if scores.shape != (len(rows), 86) or not np.isfinite(scores).all() or (scores < 0).any():
                raise ValueError(f'Invalid {arm} probabilities for {split_lock}')
            np.testing.assert_allclose(scores.sum(1), 1, rtol=0, atol=2e-6)
    metrics = read(hdn_arms / 'metrics.json')['metrics'] | read(rise / 'metrics.json')['metrics']
    return {
        'test_rows': audit['split_sizes']['test'],
        'test_cold_drugs': audit['test_novel_drugs'],
        'test_row_sha256': audit['row_index_sha256']['test'],
        'score_archive_sha256': {'hdn_family': sha256(hdn_path), 'rise_b1': sha256(rise_path)},
        'metrics': {arm: {key: metrics[arm][key] for key in METRICS} for arm in ARMS},
    }


def summarize(results):
    summary, deltas = {}, {}
    for arm in ARMS:
        summary[arm], deltas[arm] = {}, {}
        for key in METRICS:
            values = [result['metrics'][arm][key] for result in results.values()]
            base = [result['metrics']['HDN'][key] for result in results.values()]
            paired = [model - hdn for model, hdn in zip(values, base)]
            summary[arm][key] = {'mean': statistics.mean(values), 'sample_std': statistics.stdev(values)}
            deltas[arm][key] = {'mean': statistics.mean(paired), 'sample_std': statistics.stdev(paired)}
    return {'seeds': results, 'mean_and_sample_std': summary, 'paired_difference_vs_hdn': deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--audit', type=Path, required=True, help='Completed train_ddi86.py audit directory.')
    parser.add_argument('--rise-python', type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    out, audit = args.out.resolve(), args.audit.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if read(audit / 'config.json')['seeds'] != list(SEEDS):
        raise ValueError(f'Expected audited split seeds {SEEDS}')
    with FileLock(str(out / 'queue.lock'), timeout=0):
        lock = {
            'seeds': list(SEEDS),
            'benchmark': 'DrugBank 86-class directed single-drug cold-start',
            'seed_usage': 'Same seed for split and model initialization; same split across arms.',
            'hdn': {'max_epochs': 50, 'patience': 10, 'batch_size': 128, 'loss': 'cross entropy',
                    'source_sha256': {name: sha256(CODE / name) for name in
                                      ('train_ddi86.py', 'models.py', 'layers.py', 'pair_batch.py')}},
            'p8.4': {'target_vote_weight': 0.90},
            'p10': {'target_vote_weight': 0.75, 'chemical_fallback_vote_weight': 0.85},
            'rise_b1': {'reference': 'ReCoG relation context B1', 'max_epochs': 50, 'patience': 10},
            'csk_c0': {'probabilities': 'P10'},
            'split_audit_sha256': {str(seed): sha256(audit / f'seed-{seed}/split.json') for seed in SEEDS},
        }
        lock_path = out / 'protocol.json'
        if lock_path.exists() and read(lock_path) != lock:
            raise ValueError('The inputs differ from the locked comparison protocol.')
        if not lock_path.exists():
            save(lock_path, lock)
        results = {}
        for seed in SEEDS:
            results[str(seed)] = run_seed(out, audit, seed, args.rise_python.resolve())
            save(out / f'seed-{seed}/result.json', results[str(seed)])
        save(out / 'summary.json', summarize(results))
        print(f'Completed all seeds. Summary: {out / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()

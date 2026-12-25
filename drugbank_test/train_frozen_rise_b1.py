"""Retrain the archived RISE-DDI B1 configuration on a locked SA-DDI split."""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
RISE = ROOT.parents[1] / 'RISE-DDI-main/RISE-DDI-main'
ARCHIVE = RISE / 'runs/ddi86/camol-recog-seed0-50e-p10-reuse-a0'
MODEL = 'RISE-B1'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify_split(raw, split, lock, names):
    frames = [raw.iloc[indices] for indices in split['indices']]
    sizes = dict(zip(names, map(len, frames)))
    row_hashes = {
        name: hashlib.sha256(frame.index.to_numpy(dtype='<i8').tobytes()).hexdigest()
        for name, frame in zip(names, frames)
    }
    if sizes != lock['split_sizes'] or row_hashes != lock['row_index_sha256']:
        raise ValueError(f'RISE-DDI split sizes or ordered row hashes differ from HDN: {sizes}')
    if split['audit']['held_out_drug_ids'] != lock['held_out_drug_ids']:
        raise ValueError('RISE-DDI and HDN use different held-out drug IDs.')
    label_hashes = {}
    for name, frame in zip(names, frames):
        labels = frame.Y.to_numpy(dtype='<i8') - 1
        np.testing.assert_array_equal(np.unique(labels), np.arange(86))
        label_hashes[name] = hashlib.sha256(labels.tobytes()).hexdigest()
    return frames, {'split_sizes': sizes, 'row_index_sha256': row_hashes, 'label_sha256': label_hashes}


def evaluate_test(trainer, predictor, sampler, loader, kg, config, seed, test, out):
    labels = test.Y.to_numpy(dtype=np.int64) - 1
    captured = []
    original = trainer.compute_metrics

    def record(targets, probabilities):
        np.testing.assert_array_equal(targets, labels)
        captured.append(probabilities)
        return original(targets, probabilities)

    with patch.object(trainer, 'compute_metrics', record):
        result = trainer.evaluate(predictor, sampler, loader, kg, config, seed)
    probabilities, = captured
    if probabilities.shape != (len(test), 86) or not np.isfinite(probabilities).all():
        raise ValueError('RISE-B1 did not return one finite 86-class score vector per test row.')
    np.testing.assert_allclose(probabilities.sum(1), 1., atol=2e-6, rtol=0)
    pending = out / 'test-scores.pending.npz'
    np.savez_compressed(pending, row=test.index.to_numpy(dtype=np.int64), y=labels,
                        head=test.ID1.to_numpy(dtype=str), tail=test.ID2.to_numpy(dtype=str),
                        **{MODEL: probabilities})
    pending.replace(out / 'test-scores.npz')
    return result


def fit_b1(trainer, suite, config, seed, loaders, kg, ppr, relations, context, test, out):
    """Use the upstream suite's checkpoint and early-stopping policy with the requested seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    predictor, sampler = suite.make_predictor('B1', config, kg, ppr, relations, context)
    optimizers = tuple(
        torch.optim.Adam(module.parameters(), lr=lr, weight_decay=config.weight_decay, fused=True)
        for module, lr in ((predictor, config.predictor_lr), (sampler, config.sampler_lr))
    )
    train_loader, validation_loader, test_loader = loaders
    shuffle = train_loader.generator
    latest = out / 'latest.pt'
    history, best_epoch = [], 0
    if latest.is_file():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        predictor.load_state_dict(state['predictor'])
        sampler.load_state_dict(state['sampler'])
        for optimizer, weights in zip(optimizers, state['optimizers']):
            optimizer.load_state_dict(weights)
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        shuffle.set_state(state['shuffle_rng'])
        history, best_epoch = state['history'], state['best_epoch']
        del state
        print(f'{MODEL} seed {seed} resuming after epoch {len(history)}', flush=True)

    for epoch in range(len(history) + 1, config.epochs + 1):
        if best_epoch and epoch - 1 - best_epoch >= config.patience:
            break
        start = perf_counter()
        sampler.train()
        training = trainer.train_epoch(predictor, sampler, optimizers, train_loader, kg, config)
        validation = trainer.evaluate(predictor, sampler, validation_loader, kg, config, seed)
        record = {'epoch': epoch, 'seconds': perf_counter() - start, 'train': training,
                  'validation': validation, 'cached_reward_projections': config.cache_rewards,
                  'packed_mi': config.packed_mi}
        best = history[best_epoch - 1]['validation'] if best_epoch else None
        history.append(record)
        weights = {'predictor': predictor.state_dict(), 'sampler': sampler.state_dict()}
        previous_best = best_epoch
        if best is None or (validation['F1'], -validation['loss']) > (best['F1'], -best['loss']):
            best_epoch = epoch
            suite.atomic_checkpoint(out / f'best-{epoch}.pt', {'epoch': epoch, **weights})
        suite.atomic_checkpoint(latest, {
            **weights, 'optimizers': [optimizer.state_dict() for optimizer in optimizers],
            'history': history, 'best_epoch': best_epoch, 'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state(), 'shuffle_rng': shuffle.get_state(),
        })
        if previous_best and previous_best != best_epoch:
            (out / f'best-{previous_best}.pt').unlink(missing_ok=True)
        (out / 'history.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in history),
                                          encoding='utf-8')
        print(f'{MODEL} seed {seed} epoch {epoch}/{config.epochs} {json.dumps(record)}', flush=True)

    best_path = out / f'best-{best_epoch}.pt'
    state = torch.load(best_path, map_location='cpu', weights_only=True)
    predictor.load_state_dict(state['predictor'])
    sampler.load_state_dict(state['sampler'])
    del state
    metrics = evaluate_test(trainer, predictor, sampler, test_loader, kg, config, seed, test, out)
    suite.atomic_json(out / 'metrics.json', {
        'seed': seed, 'model': MODEL, 'epochs_trained': len(history), 'best_epoch': best_epoch,
        'checkpoint': best_path.name, 'checkpoint_sha256': file_sha256(best_path),
        'validation': history[best_epoch - 1]['validation'], 'metrics': {MODEL: metrics},
    })
    latest.unlink(missing_ok=True)
    print(f'{MODEL} seed {seed} test {json.dumps(metrics)}', flush=True)


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(RISE))
    import train_ddi86 as trainer
    import train_ddi86_context as suite
    from ddi86_data import KnowledgeGraph, PairDataset, collate_eval_pairs, collate_pairs, load_sa_rows, molecule_graphs
    from ddi86_reference import build_context

    torch.set_num_threads(4)
    archived_config = ARCHIVE / 'config.json'
    frozen = read_json(archived_config)
    if frozen['split'] != 'single-cold' or frozen['seeds'] != [0] or 'B1' not in frozen['cases'] or frozen['smoke_test']:
        raise ValueError('Expected the archived full-data, single-cold B1 configuration.')
    if frozen['device'] != 'cuda' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('The archived RISE-B1 configuration requires CUDA with BF16 support.')
    config = SimpleNamespace(**frozen)
    config.seeds = [args.seed]
    config.cases = ['B1']
    config.run_dir = str(out)
    config.baseline_run = None
    config.groups = None
    historical_cache = Path(config.output_dir) / 'cache'
    config.output_dir = str(out)
    sa_source = Path(config.sa_source)
    kg_source = Path(config.kg_source)
    config_record = {
        'settings': vars(config), 'seed': args.seed, 'model': MODEL,
        'archived_config': str(archived_config), 'archived_config_sha256': file_sha256(archived_config),
        'split_lock': str(args.split_lock.resolve()), 'split_lock_sha256': file_sha256(args.split_lock),
        'source_sha256': {
            str(path): file_sha256(path) for path in (
                Path(__file__), RISE / 'train_ddi86.py', RISE / 'train_ddi86_context.py',
                RISE / 'ddi86_data.py', RISE / 'ddi86_reference.py', RISE / 'data_process.py',
                RISE / 'model/ddi86_context.py', RISE / 'model/predictor.py', RISE / 'model/sampler.py',
                sa_source / 'dataset.py', sa_source / 'data/drugbank.tab',
                sa_source / 'data/preprocessed/drugbank/drug_data.pkl',
                kg_source / 'entity2id.txt', kg_source / 'networks.txt',
            )
        },
    }
    with FileLock(str(out / 'run.lock'), timeout=0):
        config_path = out / 'config.json'
        if config_path.exists() and read_json(config_path) != config_record:
            raise ValueError(f'Resume requires the same configuration, inputs and source files in {out}.')
        suite.atomic_json(config_path, config_record)
        if (out / 'metrics.json').is_file() and (out / 'test-scores.npz').is_file():
            print(f'{MODEL} seed {args.seed} results already exist in {out}', flush=True)
            return

        raw, rows, structures, splits = load_sa_rows(sa_source, ['single-cold'], [args.seed])
        split = splits['splits']['single-cold'][str(args.seed)]
        lock = read_json(args.split_lock)
        frames, split_record = verify_split(raw, split, lock, trainer.SPLIT_NAMES)
        kg = KnowledgeGraph(kg_source, rows, structures, config.fixed_num)
        if kg.signature != read_json(ARCHIVE / 'data.json')['kg_signature']:
            raise ValueError('RISE-DDI background graph differs from the archived B1 run.')
        suite.atomic_json(out / 'split.json', {'seed': args.seed, **split_record, 'kg_signature': kg.signature})
        print(f'{MODEL} seed {args.seed} locked rows {split_record["split_sizes"]}', flush=True)
        if args.audit_only:
            return

        context, audit = build_context(*frames, structures, kg, args.seed)
        suite.atomic_json(out / 'reference_graph.json', audit)
        ppr_path = historical_cache / f'ppr-v1-{kg.signature}-{config.eps:g}.npz'
        if ppr_path.is_file():
            with np.load(ppr_path) as cached:
                ppr = torch.from_numpy(cached['keys']), torch.from_numpy(cached['values'])
        else:
            ppr = kg.ppr(out / 'ppr-cache', config.eps)
        molecules = molecule_graphs(structures, kg.ids)
        relations = max(int(molecule.sp_edge_rel.max()) for molecule in molecules.values()) + 1
        loaders = [
            DataLoader(PairDataset(frame, kg.ids, molecules), batch_size=config.batch_size,
                       shuffle=i == 0, generator=torch.Generator().manual_seed(args.seed),
                       collate_fn=collate_pairs if i == 0 else collate_eval_pairs)
            for i, frame in enumerate(frames)
        ]
        fit_b1(trainer, suite, config, args.seed, loaders, kg, ppr, relations, context, frames[2], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--split-lock', required=True, type=Path)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be between 0 and 2**32 - 1.')
    run(args)

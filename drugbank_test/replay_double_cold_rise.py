"""Replay the frozen three-seed RISE-B1 checkpoints on the held-out double-cold rows."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
RISE = ROOT.parents[1] / 'RISE-DDI-main/RISE-DDI-main'
ARCHIVE = ROOT / 'save/ddi86/frozen-three-seeds'
OUTPUT = ROOT / 'save/ddi86/double-cold-three-seeds'
SEEDS = (42, 1002, 1005)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba-cache')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(RISE))
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    import train_ddi86 as trainer
    from ddi86_data import KnowledgeGraph, PairDataset, collate_eval_pairs, load_sa_rows, molecule_graphs
    from ddi86_reference import PROJECTION_WIDTH, build_context
    from train_ddi86_context import make_predictor

    from evaluate_rise_context import fixed_vote
    from train_frozen_rise_b1 import file_sha256, read_json, verify_split

    torch.set_num_threads(4)
    configs = {seed: read_json(ARCHIVE / f'seed-{seed}/rise-b1/config.json') for seed in SEEDS}
    first = SimpleNamespace(**configs[SEEDS[0]]['settings'])
    raw, rows, structures, splits = load_sa_rows(Path(first.sa_source), ['single-cold'], SEEDS)
    kg = KnowledgeGraph(Path(first.kg_source), rows, structures, first.fixed_num)
    molecules = molecule_graphs(structures, kg.ids)
    relations = max(int(molecule.sp_edge_rel.max()) for molecule in molecules.values()) + 1
    ppr_path = RISE / 'runs/ddi86/cache' / f'ppr-v1-{kg.signature}-{first.eps:g}.npz'
    with np.load(ppr_path) as payload:
        ppr = torch.from_numpy(payload['keys']), torch.from_numpy(payload['values'])
    for seed in SEEDS:
        print(f'RISE-B1 seed {seed}: reconstructing training references', flush=True)
        archive = ARCHIVE / f'seed-{seed}/rise-b1'
        score_dir = out / f'seed-{seed}'
        score_dir.mkdir(exist_ok=True)
        record = configs[seed]
        config = SimpleNamespace(**record['settings'])
        if (config.fixed_num, config.eps, config.kg_source) != (first.fixed_num, first.eps, first.kg_source):
            raise ValueError('B1 checkpoints use different background graph settings')
        lock_path = Path(record['split_lock'])
        lock = read_json(lock_path)
        assert file_sha256(lock_path) == record['split_lock_sha256']
        assert read_json(archive / 'split.json')['kg_signature'] == kg.signature
        split = splits['splits']['single-cold'][str(seed)]
        (train, valid, single), _ = verify_split(raw, split, lock, trainer.SPLIT_NAMES)
        endpoints = ['ID1', 'ID2']
        held = lock['held_out_drug_ids']
        double = rows.loc[rows[endpoints].isin(held).all(axis=1)]
        assert len(double) == lock['two_novel_rows']
        assert not set(double.index) & (set(train.index) | set(valid.index) | set(single.index))
        context, audit = build_context(train, valid, double, structures, kg, seed)
        old_audit = read_json(archive / 'reference_graph.json')
        assert audit['folds'][:-1] == old_audit['folds'][:-1]
        assert audit['folds'][-1]['reference_nodes'] == old_audit['folds'][-1]['reference_nodes']

        metadata = read_json(archive / 'metrics.json')
        checkpoint = archive / metadata['checkpoint']
        assert file_sha256(checkpoint) == metadata['checkpoint_sha256']
        predictor, sampler = make_predictor('B1', config, kg, ppr, relations, context)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert state['epoch'] == metadata['best_epoch']
        predictor.load_state_dict(state['predictor'])
        sampler.load_state_dict(state['sampler'])
        labels = double.Y.to_numpy(dtype=np.int64) - 1
        captured = []

        def capture(y, probabilities):
            np.testing.assert_array_equal(y, labels)
            captured.append(probabilities)
            return {}

        loader = DataLoader(PairDataset(double, kg.ids, molecules), batch_size=config.batch_size,
                            collate_fn=collate_eval_pairs)
        with patch.object(trainer, 'compute_metrics', capture):
            trainer.evaluate(predictor, sampler, loader, kg, config, seed)
        probability, = captured
        pair_nodes = double[endpoints].apply(lambda col: col.map(kg.ids)).to_numpy(dtype=np.int64, copy=True)
        ids = context.drug_index[torch.from_numpy(pair_nodes)]
        query = context.lookup[ids[:, 0], ids[:, 1]].long()
        assert (query >= 0).all()
        refs, strength = context.neighbors[query], context.strength[query]
        assert (refs[:, :-1] == 0).all()
        vote = fixed_vote(context, refs, strength, np.bincount(train.Y.to_numpy() - 1, minlength=86), PROJECTION_WIDTH)
        temporary = score_dir / 'rise-scores.pending.npz'
        np.savez_compressed(temporary, row=double.index, y=labels, head=double.ID1.to_numpy(dtype=str),
                            tail=double.ID2.to_numpy(dtype=str), B1=probability, B1_vote=vote,
                            covered=(refs > 0).any(dim=(1, 2)).numpy(), checkpoint_sha256=file_sha256(checkpoint))
        temporary.replace(score_dir / 'rise-scores.npz')
        del context, predictor, sampler
        print(f'RISE-B1 seed {seed}: saved {len(double):,} double-cold scores', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    run(parser.parse_args().out.resolve())

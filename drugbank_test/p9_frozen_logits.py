"""Cache raw RESCAL logits from the locked P8.4 HDN-DDI checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch

from audit_cross_model_chemical import drug_ids
from audit_p42_repeat import read_json
from train_ddi86 import GRAPH_CACHE, CollateDrugPairs, HDN_DDI, load_graphs, make_loader
from train_p84_confirmation import digest, load_cohorts


ARCHIVE = Path(__file__).resolve().parents[1] / 'save/ddi86'
HISTORICAL = ARCHIVE / 'p8-mechanism/fusion-confirmation'
OUTPUT = ARCHIVE / 'p9-short-path/seed-0'
SEED = 0
DEVELOPMENT_ARCHIVE = ARCHIVE / 'single-cold/run-4df0230d4219'


def locked_cohorts():
    _, _, cohorts, metadata = load_cohorts(DEVELOPMENT_ARCHIVE)
    protocol = read_json(HISTORICAL / 'protocol.json')
    calibration = read_json(HISTORICAL / 'calibration.json')
    checkpoint = HISTORICAL / 'init-0/best.pt'
    if (protocol['split'] != metadata or protocol['initialization'] != 0
            or calibration['protocol_sha256'] != digest(HISTORICAL / 'protocol.json')
            or calibration['model_sha256'] != digest(checkpoint)
            or calibration['calibration_row_sha256'] != metadata['row_index_sha256']['cold_validation']):
        raise ValueError('The P8.4 cohort or checkpoint differs from the archived calibration')
    return cohorts, protocol, checkpoint


def load_logits(path, rows, checkpoint, batch_size):
    with np.load(path) as saved:
        for key, expected in [('row', rows.index.to_numpy()), ('y', rows.Y.to_numpy()),
                              ('head', rows.ID1.to_numpy(dtype=str)), ('tail', rows.ID2.to_numpy(dtype=str)),
                              ('checkpoint_sha256', checkpoint), ('batch_size', batch_size)]:
            np.testing.assert_array_equal(saved[key], expected, err_msg=f'{path.name} {key}')
        logits = saved['logits']
    if logits.shape != (len(rows), 86) or not np.isfinite(logits).all():
        raise ValueError(f'Invalid raw logits in {path}')
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--parts', nargs='+', choices=('train', 'cold_validation', 'test'),
                        default=('train', 'cold_validation', 'test'))
    args = parser.parse_args()
    torch.manual_seed(SEED)
    cohorts, protocol, checkpoint = locked_cohorts()
    checkpoint_hash = digest(checkpoint)
    batch_size = protocol['baseline']['evaluation_batch_size']
    args.out.mkdir(parents=True, exist_ok=True)
    model = HDN_DDI(**protocol['baseline']['model_args']).to(args.device)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.requires_grad_(False).eval()
    needed = set().union(*(drug_ids(cohorts[name]) for name in args.parts))
    collate = CollateDrugPairs(*load_graphs(GRAPH_CACHE, needed))
    for name in dict.fromkeys(args.parts):
        rows = cohorts[name]
        path = args.out / f'{name}-logits.npz'
        if path.exists():
            load_logits(path, rows, checkpoint_hash, batch_size)
            print(f'{name} raw logits verified', flush=True)
            continue
        logits, labels = [], []
        with torch.inference_mode():
            for head, tail, cross, target in make_loader(rows, collate, batch_size):
                logits.append(model.classify(*(g.to(args.device) for g in (head, tail, cross))).cpu().numpy())
                labels.append(target.numpy())
        np.testing.assert_array_equal(np.concatenate(labels), rows.Y.to_numpy())
        pending = path.with_suffix('.pending.npz')
        np.savez_compressed(pending, logits=np.concatenate(logits), row=rows.index.to_numpy(),
                            y=rows.Y.to_numpy(), head=rows.ID1.to_numpy(dtype=str),
                            tail=rows.ID2.to_numpy(dtype=str), checkpoint_sha256=checkpoint_hash,
                            batch_size=batch_size)
        load_logits(pending, rows, checkpoint_hash, batch_size)
        pending.replace(path)
        print(f'{name} raw logits cached for {len(rows):,} rows', flush=True)


if __name__ == '__main__':
    main()

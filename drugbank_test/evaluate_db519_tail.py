"""Refit three five-expert gates on the historical DrugBank 5.1.9 cold validation sets."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import recall_score
from threadpoolctl import threadpool_limits

import evaluate_external_db519 as db
from train_db519_tail import ARMS, OUT, verified_case


def fit_gate(stack, y, membership, form):
    penalties = (1e-4, 1e-3, 1e-2, .1)
    scores = np.zeros(len(penalties))
    for fold in range(5):
        valid = membership == fold
        counts = np.bincount(y[~valid], minlength=db.C)
        for j, penalty in enumerate(penalties):
            model = stack.fit(~valid, y, counts, form, penalty, 'cuda')
            p = stack.predict(valid, model)
            correct = p[np.arange(valid.sum()), y[valid]]
            scores[j] -= np.log(np.clip(correct, 1e-12, 1)).sum()/len(y)
    best = penalties[np.argmin(scores)]
    fit = stack.fit(np.ones(len(y), bool), y, np.bincount(y, minlength=db.C), form, best, 'cuda')
    return fit, dict(l2=list(penalties), oof_nll=scores.tolist())


def evaluate(y, p, counts, masks):
    db.check_probs(p)
    pred = p.argmax(1)
    metrics = dict(accuracy=float((pred == y).mean()))
    for prefix, mask in masks.items():
        labels = y[mask]
        events = np.unique(labels)
        metrics[prefix+'macro_f1'] = float(db.f1_score(labels, pred[mask], labels=events, average='macro'))
        metrics[prefix+'macro_ap'] = float(db.average_precision_score(
            labels[:, None] == events, p[mask][:, events], average='macro'))
    tail = np.flatnonzero((counts <= np.quantile(counts, .25)) & (np.bincount(y, minlength=db.C) > 0))
    metrics['tail_macro_f1'] = float(db.f1_score(y, pred, labels=tail, average='macro'))
    metrics['tail_macro_recall'] = float(recall_score(y, pred, labels=tail, average='macro'))
    return metrics


def run_seed(rows, seed, fps, targets, old, fusion, out=OUT, ce=False):
    (parts, val, test, split), inputs = verified_case(rows, seed)
    base = db.OUT / f'seed-{seed}'
    settings = inputs['settings']
    train = parts['train']
    counts = np.bincount(train.Y, minlength=db.C)
    bank = db.partner_bank(train, test)
    folds = np.asarray(db.read_json(base / 'calibration.json')['folds'])
    assert db.read_json(base / 'calibration.json')['cold_val'] == val.cold.tolist()
    data = {}
    for key, grid in [('cold_val', val), ('cold_test', test)]:
        frame = parts[key]
        known_sim, sim = db.similarities(grid, fps, targets)
        hops = {settings['target_then_morgan_propagation'], settings['p10_diffusion_backoff']}
        pos = db.positions(grid, frame[['ID1', 'ID2']])
        data[key] = (grid, sim, db.walks(known_sim, sim, hops), bank, counts/counts.sum(), pos, settings, fusion)
    membership = folds[data['cold_val'][5]//val.width]
    cluster = data['cold_test'][5]//test.width
    masks = {'': np.ones(len(cluster), bool), 'G3_': data['cold_test'][1][0].max(1)[cluster] < .4,
             'new519_': ~np.isin(test.cold[cluster], list(old))}
    print(seed, split['sizes'], 'unseen classes', split['unseen_test_classes'], flush=True)
    arms = {db.CE: 'linear'} if ce else ARMS
    for arm, form in arms.items():
        folder = out / f'seed-{seed}' / arm
        if ce:
            folder.mkdir(parents=True, exist_ok=True)
            previous = db.read_json(base / 'results.json')
            history = previous['training'][arm]
            db.assert_artifact(base / 'ce-best.pt', history['checkpoint'])
        else:
            while not (folder / 'history.json').exists():
                time.sleep(15)
            history = db.read_json(folder / 'history.json')
            assert history['lock'] == db.fingerprint(folder / 'protocol.json')['sha256']
            assert db.read_json(folder / 'protocol.json')['split'] == split

        def stack_for(key):
            path = base / f'{key}-ce-closed.npz' if ce else folder / f'{key}.npz'
            with np.load(path) as raw:
                np.testing.assert_array_equal(raw['row'], parts[key].index)
                hdn = raw['p']
                if ce:
                    np.testing.assert_array_equal(raw['y'], parts[key].Y)
                    manifest = db.read_json(base / f'{key}-ce.json')
                    assert manifest['inputs']['checkpoint'] == history['checkpoint']
                    cache = base / f'{key}-ce.npy'
                    db.assert_artifact(cache, manifest['scores'])
                    scores = np.load(cache, mmap_mode='r')
                    expected = scores[data[key][5]] if key == 'cold_test' else scores
                    np.testing.assert_array_equal(hdn, expected)
            db.check_probs(hdn)
            streams = db.retrieval(*data[key], hdn)[0]
            return db.StackInputs(streams, 'meta_stack')

        fit, cv = fit_gate(stack_for('cold_val'), parts['cold_val'].Y.to_numpy(), membership, form)
        p = stack_for('cold_test').predict(slice(None), fit).astype(np.float32)
        y = parts['cold_test'].Y.to_numpy()
        metrics = evaluate(y, p, counts, masks)
        if ce:
            archived = previous['layers']['stage2'][db.META]['metrics']
            for key, value in metrics.items():
                np.testing.assert_allclose(value, archived[key], atol=2e-6, rtol=0, err_msg=key)
        np.savez_compressed(folder / 'predictions.npz', row=parts['cold_test'].index.to_numpy(), y=y, p=p)
        report = dict(seed=seed, arm=arm, form=form, fit=fit, cv=cv, best_epoch=history['best'],
                      metrics=metrics, rows={k:int(v.sum()) for k,v in masks.items()},
                      test_classes=len(np.unique(y)), unseen=split['unseen_test_classes'])
        db.save_json(folder / 'results.json', report)
        print(seed, arm, metrics, flush=True)
        yield dict(seed=seed, arm=arm, form=form, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ce', action='store_true')
    args = parser.parse_args()
    out = db.ARCHIVE / 'ce-refit/db519' if args.ce else OUT
    rows, mols, _ = db.dataset()
    inputs = db.read_json(db.OUT / 'summary.json')['inputs']
    files = inputs['target_files']
    channels, provenance, _ = db.bio2rdf(Path(files[0]['path']).parent)
    assert files == provenance['files']
    generator = db.rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fps = {d: generator.GetFingerprint(mol) for d, mol in mols.items()}
    tab = db.SA_DDI / 'data/drugbank.tab'
    db.assert_artifact(tab, inputs['diagnostic_db86'])
    db.assert_artifact(db.FUSION, inputs['fusion'])
    old = db.drug_ids(pd.read_csv(tab, sep='\t', usecols=['ID1', 'ID2']))
    results = []
    for seed in db.SEEDS:
        for record in run_seed(rows, seed, fps, channels['bio2rdf_target']['profiles'], old,
                               db.read_json(db.FUSION), out, args.ce):
            results.append(record)
            pd.DataFrame(results).to_csv(out / 'comparison.csv', index=False)
    frame = pd.DataFrame(results)
    assert len(frame) == (3 if args.ce else 9) and not frame.duplicated(['seed', 'arm']).any()
    summary = frame.drop(columns='seed').groupby(['arm', 'form']).agg(['mean', 'std'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    summary.to_csv(out / 'summary.csv')


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()

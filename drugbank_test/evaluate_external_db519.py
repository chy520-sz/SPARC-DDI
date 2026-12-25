"""DrugBank 5.1.9 external validation with train-only retrieval and disjoint gate fitting."""

import argparse
import ast
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import BRICS, rdFingerprintGenerator
from scipy.special import expit, logit, softmax, xlogy
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from torch_geometric.data import Data

from audit_cross_model_chemical import drug_ids
from audit_p42_repeat import read_json
from benchmark_stage1_negatives import NegativePools, batches, hash_array, per_drug, save_torch
from evaluate_long_tail_three_seeds_stage2 import summarize, write_comparison
from evaluate_nonparametric_ddi86 import p10_fusion
from evaluate_open_set_screening import (ARCHIVE, FUSION, Grid, SEEDS, ap_draws, case_inputs,
                                         event_recall, walks, weighted_mean)
from evaluate_route2_f1 import EXPERTS, StackInputs, Streams, save_json
from evaluate_single_cold_p10_gate import neighbor_quality
from evaluate_stage1_gate import (GateFit, LINEAR, NONPARAM_LINEAR, adjacency_from, assert_artifact,
                                  bootstrap_binary, build_streams, micro_draws, paired, predict_gate, similarities)
from nonparametric_ddi86 import Retrieval
from p8_mechanism_sources import bio2rdf, fingerprint
from train_ddi86 import SA_DDI, CollateDrugPairs, HDN_DDI

HERE = Path(__file__).resolve().parent
OUT = ARCHIVE / 'external-db519'
ZIP = Path('data/DrugBank5.1.9/DDI_final.zip')
C, BATCH = 142, 256
MODEL = dict(in_features=58, hidd_dim=128, kge_dim=128, heads_out_feat_params=[64]*4,
             blocks_params=[2]*4, inter_self_loops=False, reuse_self_loops=True)
BCE, CE, LA, PRIOR = 'bce', 'ce', 'logit-adjusted', 'logit-adj+prior'
GATE, PURE = 'S1_gate[bce]', 'S1_gate_nonparam'
META, RESTORED, P10 = 'MetaStack[ce]', 'MetaStack[logit-adj+prior]', 'P10[ce]'
SYSTEMS = {'E2E_KNN_Ref': ('S1_knn', 'knn'), 'E2E_Nonparam_Stack_Ref': ('S1_diff', 'NonparamStack'),
           'E2E_Nonparam_BothGated': (PURE, 'NonparamStack'),
           **{f'{GATE} × {m}': (GATE, m) for m in ('HDN[ce]', P10, META, RESTORED)}}
REFS = {'stage1': {GATE: ('S1_hybrid_diff', 'S1_diff', PURE), PURE: ('S1_diff',)},
        'stage2': {META: ('NonparamStack', P10, 'p10_diff', 'knn', 'HDN[ce]'),
                   P10: ('knn', 'p10_diff', 'HDN[ce]'), RESTORED: (META, 'NonparamStack')},
        'stage3': {f'{GATE} × {m}': tuple(SYSTEMS)[:5] for m in (META, RESTORED)}}


def atom_encoder():
    # Import just the two pure functions. The legacy module loads DB86 data at module scope.
    source = HERE / 'data_preprocessing.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('one_of_k_encoding_unk', 'atom_features')]
    scope = dict(np=np, Chem=Chem, torch=torch)
    exec(compile(tree, str(source), 'exec'), scope)
    return scope['atom_features']


def dataset():
    with ZipFile(ZIP) as archive, archive.open('DDI_final2.csv') as f:
        raw = pd.read_csv(f, usecols=['drug1', 'drug2', 'smiles1', 'smiles2', 'event_id'])
    raw = raw[raw.drug1 != raw.drug2]
    pairs = pd.concat([raw[[f'drug{i}', f'smiles{i}']].set_axis(['id', 'smiles'], axis=1)
                       for i in (1, 2)]).drop_duplicates()
    molecules, canonical = {}, {}
    with rdBase.BlockLogs():
        for drug, smiles in pairs.itertuples(index=False):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or not mol.GetNumAtoms():
                continue
            value = Chem.MolToSmiles(mol)
            if drug in canonical and canonical[drug] != value:
                raise ValueError(f'Conflicting SMILES for {drug}')
            canonical[drug] = value
            molecules[smiles] = mol
    valid = raw[raw.smiles1.isin(molecules) & raw.smiles2.isin(molecules)]
    valid = valid[valid.groupby('event_id').event_id.transform('size') >= 10]
    events = sorted(valid.event_id.unique().tolist())
    rows = valid[['drug1', 'drug2']].set_axis(['ID1', 'ID2'], axis=1).copy()
    rows['Y'] = np.searchsorted(events, valid.event_id)
    ids = sorted(drug_ids(rows))
    if (len(rows), len(ids), len(events)) != (393305, 1983, C) or rows.duplicated(['ID1', 'ID2']).any():
        raise ValueError(f'Unexpected directed dataset: {len(rows)}, {len(ids)}, {len(events)}')
    lock = dict(zip_file=fingerprint(ZIP), member='DDI_final2.csv', rdkit=rdBase.rdkitVersion,
                rows=len(rows), event_ids=events, canonical_smiles={d: canonical[d] for d in ids},
                encoder=fingerprint(HERE/'data_preprocessing.py'))
    return rows, {d: Chem.MolFromSmiles(canonical[d]) for d in ids}, lock


def graph(mol, encode):
    atoms = torch.stack([encode(a) for a in mol.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    cuts = list(BRICS.FindBRICSBonds(mol))
    n = len(atoms)
    if cuts:
        broken = BRICS.BreakBRICSBonds(mol, bonds=cuts)
        parts = [[i for i in part if i < n] for part in Chem.GetMolFrags(broken)]
        assert sorted(i for part in parts for i in part) == list(range(n))
        owner = {i: j for j, part in enumerate(parts, n) for i in part}
        bonds.extend(owner.items())
        bonds.extend((owner[a], owner[b]) for (a, b), _ in cuts if owner[a] != owner[b])
        features = torch.cat((atoms, torch.stack([atoms[p].mean(0) for p in parts])))
        types = [0]*n + [1]*len(parts)
    else:
        features, types = atoms, [1]*n
    bonds.extend((i, len(types)) for i, t in enumerate(types) if t == 1)
    y = torch.tensor(types + [2])
    x = torch.cat((torch.cat((features, atoms.mean(0, keepdim=True))), F.one_hot(y, 3).float()), dim=1)
    edges = torch.tensor(bonds, dtype=torch.long).T
    return dict(x=x, y=y, edge_index=torch.cat((edges, edges.flip(0)), dim=1).unique(dim=1))


def build_graphs(mols, source):
    path = OUT/'db519_graphs.pt'
    manifest = path.with_suffix('.json')
    if manifest.exists():
        lock = read_json(manifest)
        if source != lock['source']:
            raise ValueError('Graph source differs from provenance lock')
        assert_artifact(path, lock['graphs'])
        records = torch.load(path, map_location='cpu', weights_only=True)
    else:
        encode = atom_encoder()
        with rdBase.BlockLogs():
            records = {d: graph(m, encode) for d, m in mols.items()}
    assert list(records) == list(mols)
    graphs, fragments = {}, {}
    for d, values in records.items():
        g = Data(**values)
        g.validate(raise_on_error=True)
        assert g.x.shape == (len(g.y), 58) and torch.isfinite(g.x).all()
        assert (g.y == 1).any() and (g.y == 2).sum() == 1
        torch.testing.assert_close(g.x[:, -3:], F.one_hot(g.y, 3).float())
        graphs[d] = g
        fragments[d] = np.flatnonzero(g.y.numpy() == 1)
    if not manifest.exists():
        save_torch(path, records)
        save_json(manifest, dict(source=source, graphs=fingerprint(path)))
    return CollateDrugPairs(graphs, fragments)


def split_data(rows, seed):
    rng = np.random.default_rng([519, seed])
    ids = rng.permutation(sorted(drug_ids(rows)))
    n = round(len(ids)*.1)
    known, val, test = map(np.sort, np.split(ids, [len(ids)-2*n, len(ids)-n]))
    assert not (set(known)&set(val) or set(val)&set(test) or set(test)&set(known))
    head, tail = rows.ID1.isin(known), rows.ID2.isin(known)
    bank = rows[head & tail]
    warm_ids = []
    for _, block in bank.groupby('Y'):
        if len(block) > 1:
            warm_ids.extend(rng.choice(block.index, max(1, round(.1*len(block))), replace=False))
    train, warm = bank.drop(warm_ids), bank.loc[sorted(warm_ids)]
    cold = [rows[(head & rows.ID2.isin(group)) | (tail & rows.ID1.isin(group))] for group in (val, test)]
    parts = dict(train=train, warm_val=warm, cold_val=cold[0], cold_test=cold[1])
    assert set(train.Y) == set(bank.Y)
    assert not pd.concat(parts.values()).duplicated(['ID1', 'ID2']).any()
    audit = dict(seed=seed, known=known.tolist(), cold_val=val.tolist(), cold_test=test.tolist(),
                 sizes={k: len(v) for k,v in parts.items()},
                 hashes={k: hash_array(v.index.to_numpy(dtype='<i8')) for k,v in parts.items()},
                 observed_classes={k: sorted(set(v.Y)) for k,v in parts.items()},
                 eval_classes=sorted(set(train.Y)&set(cold[1].Y)),
                 unseen_test_classes=sorted(set(cold[1].Y)-set(train.Y)))
    return parts, Grid(known, val), Grid(known, test), audit


def indices(graphs, grid):
    return np.array([graphs.drug_indices[d] for d in np.r_[grid.known, grid.cold]])


def positions(grid, frame):
    h, t = frame.ID1.to_numpy(), frame.ID2.to_numpy()
    reverse = np.isin(h, grid.known)
    cold, partner = np.where(reverse, t, h), np.where(reverse, h, t)
    i, j = np.searchsorted(grid.cold, cold), np.searchsorted(grid.known, partner)
    np.testing.assert_array_equal(grid.cold[i], cold)
    np.testing.assert_array_equal(grid.known[j], partner)
    pos = i*grid.width + reverse*len(grid.known) + j
    assert len(np.unique(pos)) == len(frame)
    return pos


def check_probs(p):
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1.000002:
        raise ValueError('Invalid probabilities')
    if p.ndim == 2:
        np.testing.assert_allclose(p.sum(1), 1., atol=3e-6, rtol=0)


def chunks(head, tail):
    for i in range(0, len(head), BATCH):
        yield head[i:i+BATCH], tail[i:i+BATCH], i


def classify(model, batch):
    return model.classify(*(g.to('cuda', non_blocking=True) for g in batch)).float()


@torch.inference_mode()
def infer(model, graphs, pairs, executor, binary):
    model.eval()
    torch.set_float32_matmul_precision('highest')
    out = np.empty((len(pairs[0]), 1 if binary else C), np.float32)
    for batch, i in batches(graphs, chunks(*pairs), executor):
        logits = classify(model, batch)
        out[i:i+len(logits)] = (logits if binary else logits.softmax(1)).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite inference')
    if binary:
        return out.ravel()
    check_probs(out)
    return out


def edge_arrays(graphs, rows):
    return tuple(rows[k].map(graphs.drug_indices).to_numpy(dtype=np.int64) for k in ('ID1', 'ID2'))


def training_order(data, rng, limit):
    if isinstance(data, tuple):
        h, t, y = data
        order = rng.permutation(len(y))
        for j, i in enumerate(range(0, len(order), BATCH)):
            if limit and j >= limit:
                break
            take = order[i:i+BATCH]
            yield h[take], t[take], y[take]
    else:
        pool, index = data['pool'], data['index']
        order = rng.permutation(pool.positive)
        group = BATCH//3
        if limit:
            order = order[:group*limit]
        neg = pool.sample('mixed_hard_bce', order, rng)
        for i in range(0, len(order), group):
            pos = order[i:i+group]
            h, t = np.divmod(np.r_[pos, neg[i:i+group].ravel()], pool.n)
            yield index[h], index[t], np.repeat([1., 0.], [len(pos), 2*len(pos)]).astype(np.float32)


def train_model(folder, arm, seed, graphs, train, warm, counts, binary_data, executor, smoke, stamp):
    binary = arm == BCE
    epochs = 1 if smoke else (12 if binary else 30)
    torch.manual_seed(seed)
    model = HDN_DDI(**MODEL, rel_total=1 if binary else C).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0005, fused=True)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.96)
    data = binary_data if binary else (*edge_arrays(graphs, train), train.Y.to_numpy(dtype=np.int64))
    prior = np.maximum(counts, 1)
    shift = torch.tensor(.5*np.log(prior/prior.sum()), dtype=torch.float32, device='cuda')
    last, best_path = folder/f'{arm}-last.pt', folder/f'{arm}-best.pt'
    history, best = [], 0
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['lock'] != stamp:
            raise ValueError('Training checkpoint lock changed')
        history, best = state['history'], state['best']
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
    for epoch in range(len(history)+1, epochs+1):
        if not binary and history and len(history)-best >= 8:
            break
        model.train()
        torch.manual_seed(seed+epoch)
        rng = np.random.default_rng([519, seed, epoch])
        order = training_order(data, rng, 16 if smoke else None)
        torch.cuda.synchronize()
        started = perf_counter()
        stats = []
        for batch, labels in batches(graphs, order, executor):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = classify(model, batch)
            y = torch.as_tensor(labels, device='cuda')
            if binary:
                loss = F.binary_cross_entropy_with_logits(logits[:, 0], y)
            else:
                loss = F.cross_entropy(logits + shift if arm == LA else logits, y)
            loss.backward()
            if smoke:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                assert norm > 0
            optimizer.step()
            stats.append(loss.detach())
        mean_loss = float(torch.stack(stats).mean())
        elapsed = perf_counter()-started
        assert np.isfinite(mean_loss) and (not smoke or len(stats) == 16)
        start_eval = perf_counter()
        score = None
        if not binary:
            p = infer(model, graphs, edge_arrays(graphs, warm), executor, False)
            score = float(f1_score(warm.Y, p.argmax(1), labels=np.unique(warm.Y), average='macro', zero_division=0))
        if binary or not best or score > history[best-1]['warm_f1']:
            best = epoch
            save_torch(best_path, dict(model=model.state_dict(), epoch=epoch, lock=stamp))
        history.append(dict(epoch=epoch, steps=len(stats), train_seconds=elapsed, loss=mean_loss,
                            warm_f1=score, eval_seconds=perf_counter()-start_eval))
        scheduler.step()
        save_torch(last, dict(lock=stamp, history=history, best=best, model=model.state_dict(),
                              optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()))
        print(f'{arm} epoch {epoch} loss {mean_loss:.5f}, {len(stats)} steps in {elapsed:.2f}s, warm F1 {score}', flush=True)
    saved = torch.load(best_path, map_location='cpu', weights_only=True)
    assert saved['epoch'] == best and saved['lock'] == stamp
    model.load_state_dict(saved['model'])
    return model, dict(history=history, best=best, checkpoint=fingerprint(best_path))

def negative_data(train_adj, warm, grid, train_sim, index):
    pool = NegativePools(train_adj, *train_sim)
    # Quarantine held-out pair identities after computing all proximity ranks on train alone.
    reserved = adjacency_from(warm, grid.known)
    allowed = ~(train_adj | reserved)
    np.fill_diagonal(allowed, False)
    pool.uniform = np.flatnonzero(allowed)
    pool.semi_hard = pool.semi_hard[allowed.ravel()[pool.semi_hard]]
    pool.by_head = pool.complements(allowed)
    pool.by_tail = pool.complements(allowed.T)
    return dict(pool=pool, index=index, reserved=reserved)


def cache_predictions(folder, label, model, evidence, grid, graphs, pairs, executor, binary, density):
    path = folder/f'{label}.npy'
    manifest = path.with_suffix('.json')
    lock = dict(checkpoint=evidence['checkpoint'], shape=list(grid.shape),
                head=hash_array(pairs[0]), tail=hash_array(pairs[1]), binary=binary)
    if not manifest.exists():
        start = perf_counter()
        p = infer(model, graphs, pairs, executor, binary)
        if binary:
            shift = logit(density)-logit(1/3)
            p = np.column_stack((p, expit(p.astype(float)+shift).astype(np.float32)))
        pending = path.with_suffix('.pending.npy')
        np.save(pending, p, allow_pickle=False)
        pending.replace(path)
        save_json(manifest, dict(inputs=lock, scores=fingerprint(path), seconds=perf_counter()-start))
        print(f'{label} {len(p):,} rows, {perf_counter()-start:.1f}s', flush=True)
    saved = read_json(manifest)
    assert saved['inputs'] == lock
    assert_artifact(path, saved['scores'])
    p = np.load(path, mmap_mode='r')
    assert p.shape == (len(pairs[0]), 2 if binary else C) and p.dtype == np.float32
    if binary:
        np.testing.assert_allclose(p[:, 1], expit(p[:, 0].astype(float)+logit(density)-logit(1/3)), atol=1e-7)
        return p[:, 1]
    check_probs(p)
    return p


def neural(folder, seed, parts, grids, graphs, train_sim, adjacency, counts, executor, smoke, stamp):
    train, warm = parts['train'], parts['warm_val']
    index = indices(graphs, grids['cold_val'])
    data = negative_data(adjacency, warm, grids['cold_val'], train_sim, index)
    density = float(adjacency.sum() / (len(adjacency)*(len(adjacency)-1)))
    scores = {k: {} for k in grids}
    history = {}
    for arm in (BCE, CE, LA):
        model, evidence = train_model(folder, arm, seed, graphs, train, warm, counts, data, executor, smoke, stamp)
        history[arm] = evidence
        for key, grid in grids.items():
            binary = arm == BCE
            pairs = grid.pairs(indices(graphs, grid)) if binary or key == 'cold_test' else edge_arrays(graphs, parts[key])
            p = cache_predictions(folder, f'{key}-{arm}', model, evidence, grid, graphs, pairs,
                                  executor, binary, density)
            scores[key][arm] = p
            if not binary:
                closed = p[positions(grid, parts[key])] if key == 'cold_test' else p
                pending = folder/f'{key}-{arm}-closed.pending.npz'
                np.savez_compressed(pending, row=parts[key].index.to_numpy(), y=parts[key].Y.to_numpy(), p=closed)
                pending.replace(folder/f'{key}-{arm}-closed.npz')
        del model
    return scores, history, density


def partner_bank(train, grid):
    known = {d: i for i, d in enumerate(grid.known)}
    bank = {}
    for role, partner, other in (('head', 'ID2', 'ID1'), ('tail', 'ID1', 'ID2')):
        for drug, rows in train.groupby(partner):
            refs = rows[other].map(known).to_numpy(dtype=np.int64)
            order = np.argsort(refs)
            bank[drug, role] = refs[order], np.eye(C)[rows.Y.to_numpy()[order]]
    return bank


class Votes(Retrieval):
    """A single shared vote bank for a block of directed queries."""
    def __init__(self, grid, cold_sim, bank, prior, pos):
        self.similarities = dict(zip(('morgan', 'target'), cold_sim))
        self.prior = np.broadcast_to(prior, (len(pos), C)).copy()
        self.groups = []
        frame = pd.DataFrame(dict(partner=grid.known[pos % len(grid.known)],
                                  cold_role=np.where(pos % grid.width < len(grid.known), 'head', 'tail')))
        self.frame = frame
        for key, offsets in frame.groupby(['partner', 'cold_role'], sort=False).indices.items():
            if key in bank:
                refs, labels = bank[key]
                self.prior[offsets] = labels.mean(0)
                self.groups.append((offsets, np.ix_(pos[offsets]//grid.width, refs), labels))


def retrieval(grid, cold_sim, walks_by_hop, bank, prior, pos, settings, fusion, ce):
    r = Votes(grid, cold_sim, bank, prior, pos)
    fixed, (chemical, target) = r.knn(5)
    lookup = fixed['target_then_morgan_knn']
    knn = {5: fixed}
    for k in {settings[k] for k in ('target_knn', 'morgan_knn', 'target_then_morgan_knn')} - {5}:
        knn[k] = r.knn(k)[0]
    propagated = {}
    for hop in {settings['target_then_morgan_propagation'], settings['p10_diffusion_backoff']}:
        chem, hc = r.vote(walks_by_hop['morgan', hop])
        mech, ht = r.vote(walks_by_hop['target', hop])
        propagated[hop] = np.where(ht[:, None], mech, chem), ht | hc
    prop, support = propagated[settings['target_then_morgan_propagation']]
    geometry = neighbor_quality(r, r.frame, {k: len(v[0]) for k,v in bank.items()}, target)
    best = np.zeros((len(pos), 2))
    for offsets, ix, _ in r.groups:
        for j, channel in enumerate(('target', 'morgan')):
            best[offsets, j] = r.similarities[channel][ix].max(1)
    features = np.column_stack((geometry, lookup.max(1), ce.max(1), .5*np.abs(lookup-ce).sum(1),
                                -xlogy(lookup, lookup).sum(1), -xlogy(ce, ce).sum(1), best, target, chemical))
    active = np.column_stack((target, chemical, support, np.ones((len(pos), 2), bool)))
    experts = dict(zip(EXPERTS, (knn[settings['target_knn']]['target_knn'],
                                knn[settings['morgan_knn']]['morgan_knn'], prop, r.prior, ce)))
    streams = Streams(r.frame, experts, features, active, target, chemical)
    diff = propagated[settings['p10_diffusion_backoff']][0]
    scores = dict(knn=knn[settings['target_then_morgan_knn']]['target_then_morgan_knn'],
                  p10_diff=p10_fusion(diff, fixed, chemical, target, fusion))
    return streams, scores, fixed, lookup


def calibration(grid, frame, streams, binary, seed):
    pos = positions(grid, frame)
    truth = np.zeros(grid.size)
    truth[pos] = 1
    folds = np.empty(len(grid.cold), int)
    folds[np.random.default_rng([519, seed, 5]).permutation(len(folds))] = np.arange(len(folds)) % 5
    y = frame.Y.to_numpy()
    result = dict(folds=folds.tolist(), cold_val=grid.cold.tolist(), fits={}, cv={})
    for name in (NONPARAM_LINEAR, LINEAR, 'nonparam_stack', 'meta_stack'):
        is_binary = name in (NONPARAM_LINEAR, LINEAR)
        penalties = (1e-4, 1e-3, 1e-2, .1, 1.) if is_binary else (1e-4, 1e-3, 1e-2, .1)
        membership = np.repeat(folds, grid.width) if is_binary else folds[pos//grid.width]
        scores = np.zeros(len(penalties))
        if not is_binary:
            stack = StackInputs(streams, name)
        for fold in range(5):
            valid = membership == fold
            train = ~valid
            if is_binary:
                fitter = GateFit(name, binary, np.flatnonzero(train), truth[train])
            else:
                counts = np.bincount(y[train], minlength=C)
            for j, penalty in enumerate(penalties):
                if is_binary:
                    fit = fitter.fit(penalty)
                    p = predict_gate(binary, np.flatnonzero(valid), fit)[0]
                    correct = np.where(truth[valid], p, 1-p)
                else:
                    fit = stack.fit(train, y, counts, 'linear', penalty, 'cuda')
                    p = stack.predict(valid, fit)
                    correct = p[np.arange(valid.sum()), y[valid]]
                scores[j] -= np.log(np.clip(correct, 1e-12, 1)).sum()/len(membership)
            if is_binary:
                del fitter
        best = penalties[np.argmin(scores)]
        if is_binary:
            fit = GateFit(name, binary, np.arange(grid.size), truth).fit(best)
        else:
            fit = stack.fit(np.ones(len(y), bool), y, np.bincount(y, minlength=C), 'linear', best, 'cuda')
        result['fits'][name] = fit
        result['cv'][name] = dict(l2=list(penalties), oof_nll=scores.tolist())
        print(f'{name} cold-val L2 {best}, OOF NLL {scores.min():.5f}', flush=True)
    return result


def second_scores(grid, cold_sim, walk, bank, counts, settings, fusion, raw, pos, fits, folder):
    prior = counts/counts.sum()
    correction = np.maximum(counts, 1)
    correction = .5*np.log(correction/correction.sum())
    names = ('knn', 'NonparamStack', P10, META, RESTORED)
    pending = {name: folder/f'conditional-{i}.pending.npy' for i,name in enumerate(names)}
    full = {name: np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(grid.size, C))
            for name,path in pending.items()}
    closed = {}
    for first in range(0, len(grid.cold), 8):
        start, end = first*grid.width, min(first+8, len(grid.cold))*grid.width
        sl = slice(start, end)
        ce, la = raw[CE][sl], raw[LA][sl]
        restored = softmax(np.log(la.astype(float)+1e-12)+correction, axis=1)
        streams, values, fixed, lookup = retrieval(grid, cold_sim, walk, bank, prior, np.arange(start, end),
                                                   settings, fusion, ce)
        values['NonparamStack'] = StackInputs(streams, 'nonparam_stack').predict(slice(None), fits['nonparam_stack'])
        for name, p in ((CE, ce), (LA, la), (PRIOR, restored)):
            values[f'HDN[{name}]'] = p
            if name != PRIOR:
                values[f'P10[{name}]'] = p10_fusion(p, fixed, streams.chemical, streams.target, fusion)
            streams.scores['HDN'] = p
            streams.features[:, 4] = p.max(1)
            streams.features[:, 5] = .5*np.abs(lookup-p).sum(1)
            streams.features[:, 7] = -xlogy(p, p).sum(1)
            values[f'MetaStack[{name}]'] = StackInputs(streams, 'meta_stack').predict(slice(None), fits['meta_stack'])
        mask = (pos >= start) & (pos < end)
        for name, p in values.items():
            check_probs(p)
            if name not in closed:
                closed[name] = np.empty((len(pos), C), np.float32)
            closed[name][mask] = p[pos[mask]-start]
            if name in full:
                full[name][sl] = p
        del streams, values, fixed, lookup
    del full
    full = {'HDN[ce]': raw[CE]}
    for i,name in enumerate(names):
        final = folder/f'conditional-{i}.npy'
        pending[name].replace(final)
        full[name] = np.load(final, mmap_mode='r')
        np.testing.assert_array_equal(full[name][pos], closed[name])
    return closed, full


def type_metrics(y, p, cluster, w, gpu, masks, tail):
    pred = p.argmax(1)
    out = {}
    for prefix, drugs in masks.items():
        keep = drugs[cluster]
        labels, guess = y[keep], pred[keep]
        events = np.unique(labels)
        if not len(events):
            raise ValueError(f'Empty observed class set {prefix}')
        correct = labels == guess
        def mass(cols, select):
            return w @ np.bincount(cluster[keep][select]*C+cols[select],
                                    minlength=w.shape[1]*C).reshape(-1,C)
        actual = mass(labels, slice(None))
        tp = mass(labels, correct)
        f1 = 2*tp/np.maximum(actual+mass(guess, slice(None)), 1e-100)
        out[prefix+'macro_f1'] = f1[:, events].mean(1)
        probs = torch.as_tensor(p[keep], device='cuda')
        ids = torch.as_tensor(cluster[keep], device='cuda')
        ap = np.zeros(len(w))
        for c in events:
            positive = torch.as_tensor(np.flatnonzero(labels == c), device='cuda')
            ap += ap_draws(probs[:, c], positive, ids, gpu)[0]
        out[prefix+'macro_ap'] = ap/len(events)
        if not prefix:
            selected = events[tail[events]]
            out['tail_macro_f1'] = f1[:, selected].mean(1)
            out['tail_macro_recall'] = (tp[:, selected]/actual[:, selected]).mean(1)
            out['accuracy'] = tp.sum(1)/actual.sum(1)
            np.testing.assert_allclose(out['macro_f1'][0], f1_score(y,pred,average='macro',labels=events), atol=1e-9)
            np.testing.assert_allclose(out['macro_ap'][0],
                average_precision_score(y[:, None] == events, p[:, events], average='macro'), atol=2e-6)
    return out


def joint_metrics(prob, pos, labels, clusters, w, gpu, masks, tail):
    score = torch.as_tensor(prob, device='cuda')
    codes = torch.as_tensor(pos*C+labels, device='cuda')
    weights = torch.cat([gpu*torch.as_tensor(mask, device='cuda') for mask in masks.values()])
    ap = np.zeros((len(masks),len(w),C))
    for c in np.unique(labels):
        positive = torch.as_tensor(pos[labels == c], device='cuda')
        ap[:, :, c] = ap_draws(score[:,c], positive, clusters, weights)[0].reshape(len(masks),-1)
    out = {}
    for i,(prefix,mask) in enumerate(masks.items()):
        observed = np.unique(labels[mask[pos//(len(prob)//len(mask))]])
        out[prefix+'macro_aupr'] = ap[i][:,observed].mean(1)
        if not prefix:
            out['tail_macro_aupr'] = ap[i][:,observed[tail[observed]]].mean(1)
    out['recall_at_100'] = weighted_mean(event_recall(score, codes, len(masks['']))['recall_at_100'], w)
    out['micro_aupr'] = micro_draws(score, codes, gpu)
    return out

def evaluate(seed, folder, case, graphs, fps, targets, old, settings, fusion, inputs, shared, executor, smoke):
    start = perf_counter()
    parts, val, test, audit = case
    folder.mkdir(parents=True, exist_ok=True)
    lock = dict(inputs=inputs, split=audit, smoke=smoke, model=MODEL, seed=seed)
    path = folder/'protocol.json'
    if path.exists() and read_json(path) != lock:
        raise ValueError('Existing external training protocol differs')
    save_json(path, lock)
    stamp = fingerprint(path)['sha256']
    result, samples = folder/'results.json', folder/'shared-bootstrap.npz'
    if result.exists():
        report = read_json(result)
        assert report['lock'] == stamp
        assert_artifact(samples, report['shared_bootstrap'])
        with np.load(samples) as z:
            return report, {k:z[k] for k in z.files}
    print(f"seed-{seed} {audit['sizes']}, unseen test classes {audit['unseen_test_classes']}", flush=True)
    train = parts['train']
    counts = np.bincount(train.Y, minlength=C)
    adjacency = adjacency_from(train, test.known)
    assert adjacency.sum() == len(train)
    train_sim, val_sim = similarities(val, fps, targets)
    grids = dict(cold_val=val, cold_test=test)
    scores, history, density = neural(folder, seed, parts, grids, graphs, train_sim, adjacency,
                                      counts, executor, smoke, stamp)
    bank = partner_bank(train, test)
    hops = {4, settings['target_then_morgan_propagation'], settings['p10_diffusion_backoff']}
    val_walk = walks(train_sim, val_sim, hops)
    binary = build_streams(val, adjacency, val_sim, val_walk, scores['cold_val'][BCE])
    val_pos = positions(val, parts['cold_val'])
    streams = retrieval(val, val_sim, val_walk, bank, counts/counts.sum(), val_pos, settings, fusion,
                        scores['cold_val'][CE])[0]
    fitted = calibration(val, parts['cold_val'], streams, binary, seed)
    save_json(folder/'calibration.json', fitted)
    fits = fitted['fits']
    del streams, binary, val_walk
    _, cold_sim = similarities(test, fps, targets)
    walk = walks(train_sim, cold_sim, hops)
    raw = scores['cold_test']
    binary = build_streams(test, adjacency, cold_sim, walk, raw[BCE])
    first = {name:binary.fixed[name].astype(np.float32)
             for name in ('S1_partner_prior','S1_knn','S1_diff','S1_hybrid_diff')}
    first['S1_hdn[bce]'] = raw[BCE]
    for name, key in ((PURE, NONPARAM_LINEAR), (GATE, LINEAR)):
        first[name] = predict_gate(binary, np.arange(test.size), fits[key])[0].astype(np.float32)
    for p in first.values():
        check_probs(p)
    labels = parts['cold_test'].Y.to_numpy(dtype=np.int64)
    pos = positions(test, parts['cold_test'])
    cluster = pos//test.width
    truth = np.zeros(test.size, bool)
    truth[pos] = True
    masks = {'': np.ones(len(test.cold), bool), 'G3_': binary.g3,
             'new519_': np.array([drug not in old for drug in test.cold])}
    tail = counts <= np.quantile(counts, .25)
    draws = len(shared)
    w = np.vstack((np.ones(len(test.cold)), np.random.default_rng([5190,seed]).exponential(size=shared.shape), shared))
    gpu = torch.as_tensor(w, device='cuda')
    clusters = torch.arange(len(test.cold), device='cuda').repeat_interleave(test.width)
    print('Scoring Stage 1 and computing shared retrieval blocks', flush=True)
    _, one = bootstrap_binary(truth, first, binary.g3, w, gpu, clusters)
    for arm, metrics in one.items():
        per = per_drug(truth.reshape(test.shape), first[arm])[:,0]
        metrics['new519_macro_aupr'] = weighted_mean(per, w, masks['new519_'])
        del metrics['recall_at_50'], metrics['recall_at_200']
    closed, full = second_scores(test, cold_sim, walk, bank, counts, settings, fusion, raw, pos, fits, folder)
    print('Scoring Stage 2', flush=True)
    two = {name:type_metrics(labels,p,cluster,w,gpu,masks,tail) for name,p in closed.items()}
    del closed
    three = {}
    for name,(s1,s2) in SYSTEMS.items():
        print(f'Ranking {name}', flush=True)
        three[name] = joint_metrics(first[s1][:,None]*full[s2],pos,labels,clusters,w,gpu,masks,tail)
    layers, saved = {}, {}
    for stage, models in zip(REFS, (one,two,three)):
        layers[stage] = {}
        for arm, metrics in models.items():
            if not all(np.isfinite(v).all() and len(v)==1+2*draws for v in metrics.values()):
                raise ValueError(f'Invalid metric draws for {arm}')
            contrasts = {}
            for ref in REFS[stage].get(arm, ()):
                contrasts[ref], diffs = paired(metrics, models[ref], draws)
                saved.update({f'{stage}/{arm}/{ref}/{k}': v for k,v in diffs.items()})
            layers[stage][arm] = dict(metrics={k:float(v[0]) for k,v in metrics.items()}, paired_differences=contrasts)
    pending = samples.with_suffix('.pending.npz')
    np.savez_compressed(pending, **saved)
    pending.replace(samples)
    elapsed = perf_counter()-start
    projected = elapsed
    for arm, record in history.items():
        h = record['history'][0]
        steps = int(np.ceil(len(train)/(BATCH//3 if arm==BCE else BATCH)))
        projected += (12 if arm==BCE else 30)*(steps*h['train_seconds']/h['steps']+h['eval_seconds'])
        projected -= h['train_seconds']+h['eval_seconds']
    report = dict(seed=seed, lock=stamp, split=audit, training=history, density=density,
                  calibration=fingerprint(folder/'calibration.json'), shared_bootstrap=fingerprint(samples),
                  cold_test_pairs=test.size, pair_events=test.size*C, classes_observed=len(np.unique(labels)),
                  new_cold=int(masks['new519_'].sum()), g3_cold=int(binary.g3.sum()),
                  layers=layers, seconds=elapsed, projected_full_budget_seconds=projected)
    save_json(result, report)
    return report, saved


def run(smoke):
    if not torch.cuda.is_available():
        raise RuntimeError('Requires CUDA')
    start = perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    folder = OUT/'smoke' if smoke else OUT
    rows, mols, source = dataset()
    graphs = build_graphs(mols, source)
    print(f'Verified {len(rows):,} rows, {len(mols)} graphs, {graphs.features.shape}', flush=True)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fps = {d: generator.GetFingerprint(mol) for d,mol in mols.items()}
    phase3 = read_json(ARCHIVE/'open-set-screening/summary.json')['inputs']
    files = phase3['targets']
    channels, provenance, _ = bio2rdf(Path(files[0]['path']).parent)
    if files != provenance['files']:
        raise ValueError('Bio2RDF provenance mismatch')
    targets = channels['bio2rdf_target']['profiles']
    tab = SA_DDI/'data/drugbank.tab'
    assert_artifact(tab, phase3['source'])
    old = drug_ids(pd.read_csv(tab, sep='\t', usecols=['ID1','ID2']))
    assert_artifact(FUSION,phase3['fusion'])
    fusion = read_json(FUSION)
    _, protocol, settings = case_inputs(42)
    assert_artifact(protocol,read_json(ARCHIVE/'open-set-screening/seed-42/results.json')['inputs']['baseline'])
    inputs = dict(source=source['zip_file'], graphs=fingerprint(OUT/'db519_graphs.json'),
                  evaluator=fingerprint(Path(__file__)), target_files=files, diagnostic_db86=fingerprint(tab),
                  fusion=fingerprint(FUSION), retrieval=fingerprint(protocol), settings=settings)
    seeds = (42,) if smoke else SEEDS
    cases = {s:split_data(rows,s) for s in seeds}
    drugs = sorted({d for case in cases.values() for d in case[2].cold})
    draws = 4 if smoke else 1000
    shared = np.random.default_rng([5190,0]).exponential(size=(draws,len(drugs)))
    results, samples = {}, {}
    with ThreadPoolExecutor(max_workers=1) as executor:
        if smoke:
            ids = np.arange(len(mols))
            probe = HDN_DDI(**MODEL, rel_total=C).cuda()
            infer(probe, graphs, (ids, np.roll(ids, 1)), executor, False)
            del probe
        for seed,case in cases.items():
            weights = shared[:,np.searchsorted(drugs,case[2].cold)]
            results[seed],samples[seed] = evaluate(seed,folder/f'seed-{seed}',case,graphs,fps,targets,old,
                                                   settings,fusion,inputs,weights,executor,smoke)
    mean = summarize(results,samples)
    table = folder/'comparison.csv'
    write_comparison(table,results,mean)
    new = set(mols)-old
    report = dict(seeds=list(seeds), smoke=smoke, inputs=inputs, results=results, mean=mean,
                  coverage=dict(new_drugs=len(new), annotated=len(set(mols)&set(targets)),
                                new_annotated=len(new & set(targets))),
                  bootstrap=dict(draws=draws, unit='cold drug', per_seed=[5190,'seed'], shared=[5190,0]),
                  comparison=fingerprint(table), seconds=perf_counter()-start)
    save_json(folder/'summary.json', report)
    if smoke:
        hours = 3*results[42]['projected_full_budget_seconds']/3600
        print(f'Smoke passed in {report["seconds"]:.1f}s. Estimated 3-seed full budget {hours:.2f}h '
              '(16-step extrapolation, excluding incremental bootstrap time and early stopping).',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(parser.parse_args().smoke)

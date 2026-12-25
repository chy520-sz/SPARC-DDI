"""Stage 5B inner-cold calibrators and an EMA HDN objective."""
import argparse
import copy
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits

import run_v2_race_b_v3 as anchors
import run_v2_race_c as original_c
import run_v2_stage5a_summary as stage5a
from audit_cross_model_chemical import chemistry, drug_ids, group_test_drugs
from p8_mechanism_sources import bio2rdf
from run_v2_existence_probes import class_groups, data, profiles, read, row_groups, sha, write
from run_v2_race_b import (BASELINE_PARAMS, FAST_BUDGET, FAST_OUTPUT, MODEL_ARGS, SUMMARY_NAMES,
                           IndexedRows, atomic_checkpoint, history_line, locked_split, make_optimizer, prefetch,
                           require_finite, run_batches, say, set_seed, slice_score, validation_due, write_scores)
from train_ddi86 import HDN_DDI
from train_inner_coldval_backbones import hash_index, make_inner_split

OUTPUT = FAST_OUTPUT.with_name('race_c_v2_fast')
SEEDS = (42, 1002, 1005)
CALIBRATORS = ('c6', 'c7', 'c8')
ARMS = (*CALIBRATORS, 'c9')
PARENTS = ('Baseline', '+A*', '+B12', '+A*+B12')
CLASSES = np.arange(86)
EPS = 1e-6
T_GRID = (.75, 1., 1.35, 1.8, 2.4)
E_GRID = (0., .10, .25, .45)
PI_GRID = (0., .08, .20)
ETA_GRID = (0., .50, .85, .98)
BETA_GRID = (.5, 1., 2.)
DECISION_GRID = (0., .10, .20, .35)
IDENTITY = (1., 0., 0., 0., 1., 0.)  # T, alpha_E, alpha_pi, eta, beta, decision strength
EMA_START = 10
EMA_DECAY = .985
PRIOR_STRENGTH = .10
PRIOR_PSEUDOCOUNT = 5.
SMOOTHING = .03
ANTI_WEIGHT = .025
ANTI_MARGIN = .25
SLICES = original_c.SLICES


def store_npz(path, **arrays):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.pending.npz')
    np.savez_compressed(pending, **arrays)
    pending.replace(path)


def checkpoint_model(folder, seed, assets=None):
    saved = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
    metrics = read(folder / 'metrics.json')
    if (saved['model_args'] != MODEL_ARGS or saved['class_ids'] != list(range(1, 87))
            or saved['epoch'] != metrics['best_epoch'] or metrics['seed'] != seed):
        raise ValueError(f'Model or checkpoint epoch lock failed for {folder}')
    model = anchors.AnchorHDN('b12', assets) if assets is not None else HDN_DDI(**MODEL_ARGS)
    model.load_state_dict(saved['state_dict'], strict=True)
    return model.cuda().eval()


@torch.inference_mode()
def two_directions(model, indexed, reverse_only=False):
    model.eval()
    out, backwards = [], []
    loader = indexed.loader(FAST_BUDGET['evaluation_batch_size'])
    with ThreadPoolExecutor(max_workers=2) as executor:
        for h, t, graph, _ in prefetch(indexed, loader, executor):
            h, t, graph = (value.cuda(non_blocking=True) for value in (h, t, graph))
            if isinstance(model, anchors.AnchorHDN):
                H, T, _ = model.readout(h, t, graph, joined=False)
                alpha = None if reverse_only else model.co_attention(H, T)
            elif reverse_only:
                H, T = original_c.joint_embeddings(model, h, t, graph)
                alpha = None
            else:
                H, T, alpha = model.encode(h, t, graph)
            if not reverse_only:
                out.append(model.KGE.score_all(H, T, alpha))
            backwards.append(original_c.decode(model, T, H))
    reverse = torch.cat(backwards)
    require_finite(reverse, 'FP32 reverse logits')
    if reverse.dtype != torch.float32:
        raise ValueError('Reverse scores must be float32')
    if reverse_only:
        return reverse.cpu().numpy()
    forward = torch.cat(out)
    require_finite(forward, 'FP32 forward logits')
    return forward.cpu().numpy(), reverse.cpu().numpy()


def checked_inner(seed, parts, digest):
    train, warm, test = parts
    fit, monitor, valid, audit = make_inner_split(train, warm, test, seed)
    folder = stage5a.inner_ce_root(seed)
    archived = read(folder / 'inner-split.json')
    if (any(archived[k] != v for k, v in audit.items())
            or archived['outer_split_lock']['sha256'] != digest
            or read(folder / 'training-loss.json')['name'] != 'ce'):
        raise ValueError(f'Inner CE partition mismatch at seed {seed}')
    known = drug_ids(fit)
    held = set(audit['inner_cold_drugs'])
    cold_external = drug_ids(test) - drug_ids(train)
    if (held & (known | drug_ids(monitor)) or
            cold_external & (known | drug_ids(valid) | drug_ids(monitor)) or
            not set(valid.index).issubset(train.index) or set(valid.index) & (set(fit.index) | set(test.index))):
        raise ValueError(f'Inner validation seed {seed} includes fitted cold-drug features or external test rows')
    keep = ((valid.ID1.isin(known) & valid.ID2.isin(held)) | (valid.ID2.isin(known) & valid.ID1.isin(held)))
    selected = valid.loc[keep]
    path = folder / 'inner-cold-val-scores.npz'
    archived_p = stage5a.load_scores(path, valid)[keep.to_numpy()]
    hashes = stage5a.fingerprint_paths(folder / name for name in
                ('best.pt', 'inner-split.json', 'metrics.json', 'training-loss.json', 'inner-cold-val-scores.npz'))
    return fit, selected, archived_p, folder, dict(
        seed=seed, inner_train_rows=len(fit), inner_val_rows=len(selected),
        omitted_unseen_partners=int((~keep).sum()), inner_train_row_sha256=hash_index(fit),
        calibration_row_sha256=hash_index(selected), outer_split_sha256=digest,
        inner_held_train_overlap=0, outer_cold_overlap=0, sources_sha256=hashes)


def priors(train):
    _, count = profiles(train)
    by_role = count[:, :2]
    event = np.bincount(train.Y, minlength=86)
    if (event == 0).any():
        raise ValueError('Role-effective prior needs train support for all events')
    effective = by_role.sum(axis=0).astype(np.float64)**2 / (by_role**2).sum(axis=0)
    return np.log(np.sqrt(effective[0]*effective[1])+EPS), np.log(event/len(train)+EPS)


def transform(forward, reverse, train_prior, params, decision=None, both=False):
    T, a_e, a_pi, eta, beta, strength = params
    log_e, log_pi = train_prior
    adjustment = a_e*log_e + a_pi*log_pi
    head = forward / T - adjustment
    tail = reverse / T - adjustment if eta or both else None
    if eta:
        h, t = head, tail
        head = h + beta*np.log1p(-eta*softmax(t, axis=1))
        if both:
            tail = t + beta*np.log1p(-eta*softmax(h, axis=1))
    if strength:
        head = head + strength*decision
        if both:
            tail = tail + strength*decision
    return head, tail


def decision_offsets(p, y):
    """Finite-sample shrinkage of the class support/emitted-call ratio."""
    support = np.bincount(y, minlength=86)
    called = np.bincount(p.argmax(1), minlength=86)
    adjustment = np.log((support+32.)/(called+32.)).clip(-.70, .70)
    adjustment[support == 0] = 0.
    return adjustment


def exact_macro(p, y, groups, support):
    """AP equals precision at each positive threshold, including tied scores."""
    matched = np.bincount(y[p.argmax(1) == y], minlength=86)
    called = np.bincount(p.argmax(1), minlength=86)
    present = support > 0
    f1 = (2*matched[present]/(support[present] + called[present])).mean()
    ap = []
    columns = np.ascontiguousarray(p.T)
    for c, indices in groups:
        column = columns[c]
        positives = column[indices]
        recalled = len(indices) - np.searchsorted(np.sort(positives), positives, side='left')
        predicted = len(y) - np.searchsorted(np.sort(column), positives, side='left')
        ap.append((recalled/predicted).mean())
    return float(f1), float(np.mean(ap))


class Calibrator:
    def __init__(self, z, reverse, y, train_prior):
        self.z, self.reverse, self.y, self.prior = z.astype(np.float64), reverse.astype(np.float64), y, train_prior
        self.support = np.bincount(y, minlength=86)
        self.groups = [(c, np.flatnonzero(y == c)) for c in CLASSES if self.support[c]]
        self.scored = {}
        self.start = self.score(IDENTITY)
        p = softmax(self.z, axis=1)
        cls = CLASSES[self.support > 0]
        np.testing.assert_allclose(self.start[:2],
            (f1_score(y, p.argmax(1), labels=cls, average='macro', zero_division=0),
             average_precision_score(y[:,None] == cls, p[:,cls], average='macro')), atol=1e-12, rtol=0)

    def score(self, key):
        if key not in self.scored:
            h, _ = transform(self.z, self.reverse, self.prior, (*key[:5], 0.))
            p = softmax(h, axis=1)
            decision = decision_offsets(p, self.y) if key[-1] else None
            if key[-1]:
                p = softmax(h + key[-1]*decision, axis=1)
            f1, ap = exact_macro(p, self.y, self.groups, self.support)
            self.scored[key] = f1, ap, decision
        return self.scored[key]

    def choose(self, candidates):
        best = IDENTITY
        for key in dict.fromkeys(candidates):
            f1, ap, _ = self.score(key)
            if f1 + 1e-12 >= self.start[0] and ap + 1e-12 >= self.start[1]:
                bf, ba, _ = self.score(best)
                if (f1+ap, min(f1-self.start[0], ap-self.start[1])) > (bf+ba, min(bf-self.start[0], ba-self.start[1])):
                    best = key
        return best

    def fit(self):
        c6 = self.choose((T, a_e, a_pi, 0., 1., 0.) for T in T_GRID for a_e in E_GRID for a_pi in PI_GRID)
        c7 = self.choose((T, 0., 0., eta, b, 0.) for T in T_GRID for eta in ETA_GRID
                         for b in (BETA_GRID if eta else (1.,)))
        candidates = [IDENTITY, c6, c7]
        candidates.extend((T, c6[1], c6[2], c7[3], c7[4], 0.) for T in (c6[0], c7[0], 1.))
        c8 = self.choose(candidates)
        axes = (T_GRID, E_GRID, PI_GRID, ETA_GRID, BETA_GRID, DECISION_GRID)
        for _ in range(2):
            for i, grid in enumerate(axes):
                # Coordinate search at the current joint solution.
                candidates = [c8, *(c8[:i]+(value,)+c8[i+1:] for value in grid)]
                c8 = self.choose(candidates)
        selected = {}
        for name, key in zip(CALIBRATORS, (c6,c7,c8)):
            f1, ap, decision = self.score(key)
            selected[name] = dict(params=key, F1=f1, AUPR=ap,
                                  delta_F1=f1-self.start[0], delta_AP=ap-self.start[1],
                                  decision_offsets=decision.tolist() if decision is not None else None)
        return selected


def calibrate_one(seed, parts, digest, collate):
    directory = OUTPUT / 'inner' / f'seed-{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    cpath = directory / 'calibration.json'
    fit, selected, archived_p, folder, audit = checked_inner(seed, parts, digest)
    if cpath.exists():
        saved = read(cpath)
        if saved['provenance'] != audit or saved['inner_logits_sha256'] != sha(directory / 'scores.npz'):
            raise ValueError('Calibration provenance changed')
        return saved
    path = directory / 'scores.npz'
    if not path.exists():
        model = checkpoint_model(folder, seed)
        forward, reverse = two_directions(model, IndexedRows(selected, collate))
        store_npz(path, row=selected.index.to_numpy(), y=selected.Y.to_numpy(), logits=forward,
                  reverse_logits=reverse, checkpoint_sha256=sha(folder/'best.pt'))
    with np.load(path, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['row'], selected.index)
        np.testing.assert_array_equal(cache['y'], selected.Y)
        if str(cache['checkpoint_sha256']) != sha(folder/'best.pt'):
            raise ValueError('Cached logits disagree with the archived inner model')
        f, rev = cache['logits'], cache['reverse_logits']
    start_collision = float((f.argmax(1)==rev.argmax(1)).mean())
    proxy = Calibrator(f, rev, selected.Y.to_numpy(), priors(fit))
    methods = proxy.fit()
    for item in methods.values():
        offsets = np.asarray(item['decision_offsets']) if item['decision_offsets'] is not None else None
        a,b = transform(proxy.z, proxy.reverse, proxy.prior, item['params'], offsets, both=True)
        item['collision_rate'] = float((a.argmax(1)==b.argmax(1)).mean())
    report = dict(provenance=audit, inner_logits_sha256=sha(path), methods=methods, tried=len(proxy.scored),
                  selection='Max mean inner macro-F1/AP subject to both at least inner identity; ties retain first solution.',
                  parameter_order=['T','alpha_E','alpha_pi','eta','beta','decision_strength'],
                  prior='role-effective count and event frequencies of inner_train for fitting; corresponding outer_train for application',
                  archived_inner_score_argmax_agreement=float((f.argmax(1)==archived_p.argmax(1)).mean()),
                  identity=dict(F1=proxy.start[0], AUPR=proxy.start[1], collision_rate=start_collision),
                  grid=dict(T=T_GRID,alpha_E=E_GRID,alpha_pi=PI_GRID,eta=ETA_GRID,
                            beta=BETA_GRID,decision_strength=DECISION_GRID))
    write(cpath, report)
    say(f'calibration seed {seed}: {len(proxy.scored)} candidates ' + json.dumps(
        {k:{m:item[m] for m in ('params','delta_F1','delta_AP','collision_rate')}
         for k,item in methods.items()}, allow_nan=False))
    return report


def archived_forward(folder, test, digest):
    cfg = read(folder / 'config.json')
    if cfg['split_sha256'] != digest or sha(folder/'split.json') != digest:
        raise ValueError(f'Outer score archive disagrees with test split: {folder}')
    path = folder / 'test-scores.npz'
    p = stage5a.load_scores(path, test)
    with np.load(path, allow_pickle=False) as scores:
        z = scores['logits']
    if z.dtype != np.float32 or z.shape != p.shape or not np.isfinite(z).all():
        raise ValueError(f'Invalid archived logits at {folder}')
    np.testing.assert_allclose(softmax(z, axis=1), p, atol=1e-6, rtol=1e-6)
    return z, p, sha(path)


class LockedOuterInputs:
    def __init__(self, rows, collate):
        self.collate = collate
        self.fps, self.sizes = chemistry(drug_ids(rows))
        self.stage5 = read(stage5a.OUTPUT / 'summary.json')
        self.asset_morgan = None
        self.target_profiles = None

    def archived_assets(self, seed, train):
        folder = anchors.folder_for('b12', seed)
        audit = read(folder/'target-audit.json')
        cfg = read(folder/'config.json')
        if (sorted(drug_ids(train)) != audit['fit_drug_ids'] or audit['fit_cold_drug_overlap'] != 0):
            raise ValueError('B12 target transform is not the original seed-specific train fit')
        if self.target_profiles is None:
            source_files = audit['source']['files']
            channels, provenance, _ = bio2rdf(Path(source_files[0]['path']).parent)
            if provenance['files'] != source_files:
                raise ValueError('B12 source snapshot differs from archive')
            self.target_profiles = channels['bio2rdf_target']['profiles']
        ordered = list(self.collate.drug_indices)
        if self.asset_morgan is None:
            self.asset_morgan = np.stack([np.asarray(self.fps[d], dtype=np.float32) for d in ordered])
        if anchors.hash_array(self.asset_morgan) != cfg['morgan']['fingerprint_sha256']:
            raise ValueError('B12 Morgan input differs from the archived model')
        with np.load(folder/'target-transform.npz', allow_pickle=False) as saved:
            v, idf, components = saved['vocabulary'].tolist(), saved['idf'], saved['components']
        if (anchors.ids_hash(v) != audit['vocabulary_sha256'] or anchors.hash_array(idf) != audit['idf_sha256']
                or anchors.hash_array(components) != audit['svd_sha256']):
            raise ValueError('B12 fitted transform checksum mismatch')
        m = anchors.target_matrix(ordered, self.target_profiles, v)
        z = np.asarray(m.multiply(idf).tocsr() @ components.T, dtype=np.float32)
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        valid = (m.getnnz(axis=1)>0) & (norms.ravel()>1e-8)
        z *= np.where(valid[:,None], math.sqrt(128)/np.maximum(norms,1e-8), 0.)
        return SimpleNamespace(morgan=torch.from_numpy(self.asset_morgan).cuda(),
                               true_target=torch.from_numpy(z).cuda(), usable_target=torch.from_numpy(valid).cuda())

    def reverse(self, seed, parts, digest, z0, zb):
        train, _, test = parts
        base = anchors.folder_for('baseline', seed)
        b12 = anchors.folder_for('b12', seed)
        d = OUTPUT / 'outer-inputs' / f'seed-{seed}'
        d.mkdir(parents=True, exist_ok=True)
        path = d / 'reverse-logits.npz'
        checkpoints = (sha(base/'best.pt'), sha(b12/'best.pt'))
        if not path.exists():
            m = checkpoint_model(base, seed)
            r0 = two_directions(m, IndexedRows(test, self.collate), reverse_only=True)
            m = checkpoint_model(b12, seed, self.archived_assets(seed, train))
            rb = two_directions(m, anchors.AnchorRows(test, self.collate), reverse_only=True)
            # B12's side information stays attached to its molecule when order is reversed.
            sample = np.array([0, len(test)//4, len(test)//2, len(test)-1])
            tiny = anchors.AnchorRows(test.iloc[sample], self.collate)
            h,t,g,_ = (value.cuda() for value in tiny.batch(torch.arange(len(sample))))
            with torch.inference_mode():
                checks = m.classify(h.clone(),t.clone(),g.clone()).cpu().numpy()
                H,T,_ = m.readout(h.clone(),t.clone(),g.clone(),joined=False)
                rev_check = original_c.decode(m,T,H)
                flipped = g.clone()
                flipped.edge_index = g.edge_index.flip(0)
                actual = m.classify(t,h,flipped)
                torch.testing.assert_close(actual,rev_check,atol=5e-5,rtol=2e-5)
                np.testing.assert_allclose(checks,zb[sample],atol=2e-4,rtol=2e-5)
            store_npz(path,row=test.index.to_numpy(),split_sha256=digest,checkpoint_sha256=checkpoints,
                      baseline_reverse=r0,b12_reverse=rb)
        with np.load(path,allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['row'],test.index)
            np.testing.assert_array_equal(saved['checkpoint_sha256'],checkpoints)
            if str(saved['split_sha256']) != digest:
                raise ValueError('Outer reverse cache split mismatch')
            r0,rb = saved['baseline_reverse'],saved['b12_reverse']
        if r0.shape!=z0.shape or rb.shape!=zb.shape or not np.isfinite(r0).all() or not np.isfinite(rb).all():
            raise ValueError('Outer reverse cache has invalid logits')
        return r0,rb

    def prepare(self, seed, locked):
        parts,audit,_,_,digest = locked
        train,_,test = parts
        anchor = anchors.checked_anchor(seed,parts,audit,digest)
        accepted = self.stage5['per_seed'][str(seed)]
        if accepted['split_sha256'] != digest:
            raise ValueError('Stage 5A uses different outer rows')
        z0,p0,h0 = archived_forward(anchors.folder_for('baseline',seed),test,digest)
        zb,pb,hb = archived_forward(anchors.folder_for('b12',seed),test,digest)
        chemical_path = stage5a.OUTPUT / f'seed-{seed}' / 'chem-knn-test.npz'
        hashes = accepted['source_scores_sha256']
        if (h0,hb,sha(chemical_path)) != (hashes['Baseline'],hashes['B12'],hashes['chemical_votes']):
            raise ValueError('Stage 5A export changed')
        with np.load(chemical_path,allow_pickle=False) as cache:
            np.testing.assert_array_equal(cache['row'],test.index)
            if str(cache['split_sha256'])!=digest or str(cache['train_rows_sha256'])!=hash_index(train):
                raise ValueError('Chemical source split changed')
            vote,active = cache['votes'],cache['active']
        frame,_ = group_test_drugs(train,test,self.fps,self.sizes)
        reverse_frame = frame.copy()
        reverse_frame['cold_role'] = frame.cold_role.map({'head':'tail','tail':'head'})
        rv,rm = stage5a.chemical_votes(train,reverse_frame,self.fps)
        weight=accepted['weight']
        r0,rb = self.reverse(seed,parts,digest,z0,zb)
        pa=stage5a.fuse(p0,vote,active,weight)
        pab=stage5a.fuse(pb,vote,active,weight)
        ra=stage5a.fuse(softmax(r0.astype(np.float64),axis=1),rv,rm,weight)
        rab=stage5a.fuse(softmax(rb.astype(np.float64),axis=1),rv,rm,weight)
        log=lambda a: np.log(np.maximum(a,1e-30))
        parent=dict(zip(PARENTS,((z0,r0,p0),(log(pa),log(ra),pa),(zb,rb,pb),(log(pab),log(rab),pab))))
        return dict(anchor=anchor, frame=frame, parent=parent, chemical=(vote,active,rv,rm,weight), accepted=accepted,
                    classes=class_groups(train), prior=priors(train))


def collision_metrics(p, reverse, y, frame, classes):
    groups=row_groups(frame)
    groups.update({name: mask[y] for name,mask in classes.items()})
    same=p.argmax(1)==reverse.argmax(1)
    return {name:dict(rows=int(mask.sum()), rate=float(same[mask].mean()) if mask.any() else None)
            for name,mask in groups.items()}


def compare_scores(test, outer, p, rev, t_parent, parent_scores=None):
    y=test.Y.to_numpy()
    metrics=slice_score(p,y,outer['frame'],outer['classes'])
    collisions=collision_metrics(p,rev,y,outer['frame'],outer['classes'])
    if parent_scores is None:
        _,r,base=outer['parent'][t_parent]
        parent_metrics=slice_score(base,y,outer['frame'],outer['classes'])
        parent_collisions=collision_metrics(base,r,y,outer['frame'],outer['classes'])
    else:
        parent_metrics,parent_collisions=parent_scores
    pairs={group:dict(arm=row, baseline=parent_metrics[group],
                     delta={key:row[key]-parent_metrics[group][key] for key in SUMMARY_NAMES},
                     collision=collisions[group]['rate'], baseline_collision=parent_collisions[group]['rate'],
                     delta_collision=collisions[group]['rate']-parent_collisions[group]['rate'])
           for group,row in metrics.items()}
    return pairs


def standalone_calibration(seed, test, outer, cal):
    y=test.Y.to_numpy()
    report={}
    aliases=dict(zip(PARENTS,('Baseline','+A*','+B*','+A*+B*')))
    parents={}
    for name,(_,reverse,base) in outer['parent'].items():
        metric=slice_score(base,y,outer['frame'],outer['classes'])
        for group,cell in metric.items():
            np.testing.assert_allclose([cell[k] for k in SUMMARY_NAMES],
               [outer['accepted']['models'][aliases[name]][group][k] for k in SUMMARY_NAMES],atol=1e-12,rtol=0)
        parents[name]=(metric,collision_metrics(base,reverse,y,outer['frame'],outer['classes']))
    for arm in CALIBRATORS:
        settings=cal['methods'][arm]
        params=tuple(settings['params'])
        offsets=np.asarray(settings['decision_offsets']) if settings['decision_offsets'] is not None else None
        report[arm]={}
        for name,(forward,reverse,archive_p) in outer['parent'].items():
            z, rev=transform(forward.astype(np.float64),reverse.astype(np.float64),outer['prior'],params,offsets,both=True)
            # Preserve archived p exactly when the operation has no effect.
            identity=(params[0]==1 and not any(params[i] for i in (1,2,3,5)))
            p=archive_p if identity else softmax(z,axis=1)
            if not np.isfinite(p).all() or not np.isfinite(rev).all():
                raise FloatingPointError(f'Invalid {arm} probabilities')
            paired=compare_scores(test,outer,p,rev,name,parents[name])
            report[arm][name]=paired
            if name=='Baseline':
                out=OUTPUT/arm/f'seed-{seed}'
                store_npz(out/'test-scores.npz',row=test.index.to_numpy(),y=y,logits=z,p=p,
                          reverse_logits=rev,split_sha256=outer['anchor']['split_sha256'])
                config=dict(arm=arm,seed=seed,outer_anchor=outer['anchor'],inner_settings=settings,
                            calibration_sources=cal['provenance'],out_prior_source='outer_train only')
                if not (out/'config.json').exists(): write(out/'config.json',config)
                if not (out/'slice-metrics.json').exists(): write(out/'slice-metrics.json',paired)
        say(f'{arm} seed {seed} complete ' + json.dumps({name:{'delta':row['All']['delta'],
                 'collision_delta':row['All']['delta_collision']} for name,row in report[arm].items()},allow_nan=False))
    return report,parents


def c9_loss(model, h, t, cross, labels, offsets, train_offset, antisym_active):
    H,T=original_c.joint_embeddings(model,h,t,cross)
    forward=original_c.decode(model,H,T).float()
    reverse=original_c.decode(model,T,H).float()
    ce=F.cross_entropy(forward+train_offset,labels,label_smoothing=SMOOTHING)
    true=labels[:,None]
    margin=reverse.gather(1,true).squeeze(1)-forward.gather(1,true).squeeze(1)+ANTI_MARGIN
    anti=ANTI_WEIGHT*(F.softplus(margin)*antisym_active[offsets]).mean()
    return ce+anti,ce,anti


def c9_epoch(model, train, loader, optimizer, executor, train_offset, antisym_active, ema):
    model.train()
    totals=torch.zeros(3,device='cuda',dtype=torch.float64)
    steps=count=0
    if ema is not None:
        shadow=[p for p in ema.parameters()]
        live=[p.detach() for p in model.parameters()]
    for h,t,cross,labels,offsets in prefetch(train,loader,executor):
        h,t,cross,labels,offsets=(v.cuda(non_blocking=True) for v in (h,t,cross,labels,offsets))
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            loss,ce,anti=c9_loss(model,h,t,cross,labels,offsets,train_offset,antisym_active)
        loss.backward()
        optimizer.step()
        if ema is not None:
            torch._foreach_lerp_(shadow,live,1-EMA_DECAY)
        totals.add_(torch.stack((loss,ce,anti)).detach(),alpha=len(labels))
        steps+=1
        count+=len(labels)
    require_finite(totals,'C9 losses')
    require_finite(torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()])), 'C9 parameters')
    if count != len(train.rows):
        raise ValueError('C9 batch journal omitted outer-train rows')
    loss,ce,anti=(totals/count).tolist()
    return dict(train_loss=loss,train_ce=ce,weighted_antisym=anti,train_batches=steps,ema_active=ema is not None)


def fit_c9(seed, train, warm, collate, compute, anchor):
    out=OUTPUT/'c9'/f'seed-{seed}'
    out.mkdir(parents=True,exist_ok=True)
    set_seed(seed)
    model=HDN_DDI(**MODEL_ARGS).cuda()
    if sum(p.numel() for p in model.parameters()) != BASELINE_PARAMS:
        raise ValueError('C9 must preserve HDN-DDI parameterization')
    train_features=original_c.TrainStatistics(train)
    meta=train_features.meta
    if meta['row_index_sha256'] != hash_index(train):
        raise ValueError('C9 objective statistics differ from outer-train rows')
    effective=np.sqrt(np.asarray(meta['effective_head'])*meta['effective_tail']) + PRIOR_PSEUDOCOUNT
    z=PRIOR_STRENGTH*np.log(effective/effective.sum())
    shift=torch.as_tensor(z,device='cuda',dtype=torch.float32)
    config=dict(arm='c9',seed=seed,protocol='fast',**FAST_BUDGET,model_args=MODEL_ARGS,
                parameters=BASELINE_PARAMS,baseline_fast=anchor,split_sha256=anchor['split_sha256'],
                train_row_sha256=hash_index(train),source_script_sha256=sha(Path(__file__)),
                optimizer='torch.optim.Adam(fused=True)', scheduler='ExponentialLR',
                train_autocast='bfloat16',dtype='float32',tf32=False,
                validation_epochs=[e for e in range(1,31) if validation_due(e,True)],
                early_stopping='8 elapsed epochs since best eligible EMA validation',
                ema_start_epoch=EMA_START,ema_decay=EMA_DECAY,ema_tick='every optimizer step from epoch 10',
                eligible_for_checkpoint='EMA validation only',label_smoothing=SMOOTHING,
                role_effective_tau=PRIOR_STRENGTH,role_effective_additive_smoothing=PRIOR_PSEUDOCOUNT,
                antisym_weight=ANTI_WEIGHT,antisym_margin=ANTI_MARGIN,
                train_reverse_same_event_rows=meta['train_reverse_same_event_rows'],offsets=z.tolist())
    config_path=out/'config.json'
    resume=config_path.exists()
    split_bytes=(Path(anchor['folder'])/'split.json').read_bytes()
    if resume:
        if read(config_path)!=config or (out/'split.json').read_bytes()!=split_bytes:
            raise ValueError('C9 resume config differs from the saved experiment')
    else:
        with (out/'split.json').open('xb') as handle:
            handle.write(split_bytes)
        write(config_path,config)
    tr=original_c.TrainRows(train,collate)
    va=IndexedRows(warm,collate)
    rng=torch.Generator().manual_seed(seed)
    loader=tr.loader(FAST_BUDGET['batch_size'],rng)
    warm_loader=va.loader(FAST_BUDGET['evaluation_batch_size'])
    opt=make_optimizer(model,FAST_BUDGET,fast=True)
    scheduler=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=FAST_BUDGET['lr_gamma'])
    first,best,best_val,stopped=original_c.restore_training(model,opt,scheduler,rng,out,resume)
    ema=None
    if resume and first>EMA_START:
        prior=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        ema=copy.deepcopy(model).requires_grad_(False).eval()
        ema.load_state_dict(prior['ema_state'],strict=True)
        del prior
    path=out/'history.jsonl'
    say(f'c9 seed {seed} begin epochs {first} to {stopped or FAST_BUDGET["epochs"]}')
    with ThreadPoolExecutor(max_workers=2) as executor,path.open('a',encoding='utf-8') as history:
        for epoch in range(first,(stopped or FAST_BUDGET['epochs'])+1):
            start=perf_counter()
            if epoch==EMA_START:
                ema=copy.deepcopy(model).requires_grad_(False).eval()
            lr=scheduler.get_last_lr()[0]
            record=c9_epoch(model,tr,loader,opt,executor,shift,train_features.antisym_active,ema)
            train_seconds=perf_counter()-start
            val=None
            eligible=is_best=False
            if validation_due(epoch,True):
                evaluation=ema if ema is not None else model
                loss,p,y,_=run_batches(evaluation,va,warm_loader,executor)
                val=dict(loss=loss,**compute(p,y))
                eligible=ema is not None
                if eligible and (best_val is None or (val['F1'],-loss)>(best_val['F1'],-best_val['loss'])):
                    is_best,best_val=True,val
                    best=dict(arm='c9',seed=seed,protocol='fast',epoch=epoch,weight_kind='EMA',
                              class_ids=list(range(1,87)),model_args=MODEL_ARGS,
                              state_dict={key:value.detach().cpu() for key,value in ema.state_dict().items()})
                    atomic_checkpoint(out/'best.pt',best)
                if eligible and epoch-best['epoch']>=FAST_BUDGET['patience']:
                    stopped=epoch
            scheduler.step()
            record.update(epoch=epoch,lr=lr,train_seconds=train_seconds,seconds=perf_counter()-start,
                          validation=val,checkpoint_eligible=eligible,is_best=is_best,patience_trigger_epoch=stopped)
            atomic_checkpoint(out/'last.pt',dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),
                              scheduler=scheduler.state_dict(),best=best,best_validation=best_val,
                              patience_trigger_epoch=stopped,record=record,sampler_rng=rng.get_state(),
                              cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                              ema_state=ema.state_dict() if ema is not None else None))
            history_line(history,record)
            say(f'c9 seed {seed} epoch {epoch}/30 ' + json.dumps(record,allow_nan=False))
            if stopped is not None:
                break
    journal=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if [r['epoch'] for r in journal]!=list(range(1,(stopped or FAST_BUDGET['epochs'])+1)):
        raise ValueError('C9 epoch count is incomplete')
    chosen=max((r for r in journal if r['checkpoint_eligible']),
               key=lambda r:(r['validation']['F1'],-r['validation']['loss']))
    if best['epoch']!=chosen['epoch'] or best_val!=chosen['validation']:
        raise ValueError('C9 warm-val checkpoint selection does not agree with EMA history')
    model.load_state_dict(best['state_dict'],strict=True)
    return model, best['epoch'], best_val, stopped, journal


def run_c9(seed, parts, collate, compute, outer):
    train,warm,test=parts
    out=OUTPUT/'c9'/f'seed-{seed}'
    if (out/'metrics.json').exists():
        return read(out/'preview.json')
    model,best,val,stopped,journal=fit_c9(seed,train,warm,collate,compute,outer['anchor'])
    va=IndexedRows(warm,collate)
    with ThreadPoolExecutor(max_workers=2) as executor:
        validation=run_batches(model,va,va.loader(512),executor,save_logits=True)
    _,vp,vy=write_scores(out,'validation',warm,validation)
    np.testing.assert_allclose(compute(vp,vy)['F1'],val['F1'],rtol=0,atol=1e-4)
    z,rev=two_directions(model,IndexedRows(test,collate))
    y=test.Y.to_numpy()
    cuda_scores=torch.from_numpy(z).cuda()
    p=cuda_scores.softmax(1).cpu().numpy()
    loss=F.cross_entropy(cuda_scores,torch.as_tensor(y.copy(),device='cuda')).item()
    _,p,_=write_scores(out,'test',test,(loss,p,y,z))
    store_npz(out/'reverse-test-logits.npz',row=test.index.to_numpy(),logits=rev)
    base=compare_scores(test,outer,p,rev,'Baseline')
    vote,active,rv,rm,weight=outer['chemical']
    pa=stage5a.fuse(p,vote,active,weight)
    ra=stage5a.fuse(softmax(rev.astype(np.float64),axis=1),rv,rm,weight)
    augmented=compare_scores(test,outer,pa,ra,'+A*')
    preview={'Baseline':base,'+A*':augmented}
    metrics=dict(arm='c9',seed=seed,actual_epochs=len(journal),best_epoch=best,patience_trigger_epoch=stopped,
                 weight_kind='EMA',validation=val,test=dict(loss=loss,**compute(p,y)),
                 train_compute_seconds=sum(r['seconds'] for r in journal))
    for name,result in [('slice-metrics.json',base),('preview.json',preview)]:
        if not (out/name).exists(): write(out/name,result)
    write(out/'metrics.json',metrics)
    say(f'c9 seed {seed} complete ' + json.dumps(dict(metrics=metrics,delta=base['All']['delta'],
                 collision_delta=base['All']['delta_collision']),allow_nan=False))
    return preview


def summarize_results(reports):
    result={}
    for arm in ARMS:
        parents=list(reports[0][arm])
        result[arm]={}
        for parent in parents:
            groups={}
            for group in SLICES:
                rows=[seed[arm][parent][group] for seed in reports]
                groups[group]=dict(
                    metrics={metric:stage5a.mean_sd([r['arm'][metric] for r in rows]) for metric in SUMMARY_NAMES},
                    parent={metric:stage5a.mean_sd([r['baseline'][metric] for r in rows]) for metric in SUMMARY_NAMES},
                    delta={metric:stage5a.mean_sd([r['delta'][metric] for r in rows]) for metric in SUMMARY_NAMES},
                    collision=stage5a.mean_sd([r['collision'] for r in rows]),
                    parent_collision=stage5a.mean_sd([r['baseline_collision'] for r in rows]),
                    delta_collision=stage5a.mean_sd([r['delta_collision'] for r in rows]))
            rows=[r[arm][parent]['All']['delta'] for r in reports]
            result[arm][parent]=dict(groups=groups,dual_positive_seeds=[seed for seed,r in zip(SEEDS,rows)
                                   if r['F1']>1e-10 and r['AUPR']>1e-10])
    return result


def show(point, signed=False):
    return f"{original_c.rate(point['mean'],signed)} ± {original_c.rate(point['std'])}"


def leaderboard(calibration,reports):
    result=summarize_results(reports)
    best=max(ARMS,key=lambda a:(result[a]['Baseline']['groups']['All']['metrics']['F1']['mean'],
                               result[a]['Baseline']['groups']['All']['metrics']['AUPR']['mean']))
    winners=[arm for arm in CALIBRATORS if result[arm]['Baseline']['dual_positive_seeds']==list(SEEDS)
             and result[arm]['+A*+B12']['dual_positive_seeds']==list(SEEDS)]
    full_baseline_dual=[arm for arm in ARMS if result[arm]['Baseline']['dual_positive_seeds']==list(SEEDS)]
    lines=['# 阶段 5B · 冷校准与 EMA 三种子赛马','',
           'Δ 按同种子同一测试行计算，单位为百分点。标准差为样本标准差。'
           '候选晋级要求单加于基线、叠加于 A*+B12 两种条件均在三个种子上 F1/AP 双升。'
           '内层参数按每个种子独立锁定，组合共用同一校准参数。','',
           '## 全量逐种子','']
    rows=[]
    for i,seed in enumerate(SEEDS):
        reference=reports[i]['c6']['Baseline']['All']
        rows.append((seed,'baseline_fast',*(original_c.rate(reference['baseline'][k]) for k in SUMMARY_NAMES),
                     '—','—','—',original_c.rate(reference['baseline_collision']),'—'))
        for arm in ARMS:
            item=reports[i][arm]['Baseline']['All']
            rows.append((seed,arm.upper(),*(original_c.rate(item['arm'][k]) for k in SUMMARY_NAMES),
                         *(original_c.rate(item['delta'][k],True) for k in SUMMARY_NAMES),
                         original_c.rate(item['collision']),original_c.rate(item['delta_collision'],True)))
    original_c.table(lines,['Seed','模型','F1 %','AP %','Recall %','ΔF1','ΔAP','ΔRecall','碰撞 %','Δ碰撞'],rows)
    lines.extend(['','## 全量均值 ± 标准差',''])
    base=result['c6']['Baseline']['groups']['All']
    rows=[('baseline_fast',*(show(base['parent'][k]) for k in SUMMARY_NAMES),
           '—','—','—',show(base['parent_collision']),'—','—')]
    for arm in ARMS:
        item=result[arm]['Baseline'];g=item['groups']['All']
        rows.append((arm.upper(),*(show(g['metrics'][k]) for k in SUMMARY_NAMES),
                     *(show(g['delta'][k],True) for k in SUMMARY_NAMES),show(g['collision']),
                     show(g['delta_collision'],True),f"{len(item['dual_positive_seeds'])}/3"))
    original_c.table(lines,['模型','F1 %','AP %','Recall %','ΔF1','ΔAP','ΔRecall','碰撞 %','Δ碰撞','双升种子'],rows)
    lines.extend(['','## 九切片配对均值 ± 标准差',''])
    original_c.table(lines,['模型','切片','F1 %','AP %','Recall %','ΔF1','ΔAP','ΔRecall','碰撞 %','Δ碰撞'],
       [(arm.upper(),group,*(show(g['metrics'][k]) for k in SUMMARY_NAMES),
         *(show(g['delta'][k],True) for k in SUMMARY_NAMES),show(g['collision']),show(g['delta_collision'],True))
        for arm in ARMS for group,g in result[arm]['Baseline']['groups'].items()])
    lines.extend(['','## 叠加预览','',
                  'A* 的反向概率由换向后同搭档同角色的纯化学票和反向基模型概率组成。'
                  'C9 是重训后的参数，可以直接与 A* 融合。B12 上的 C9 训练目标需要联合训练，'
                  '本表保留 C6–C8 的零训练叠加结果。',''])
    rows=[]
    for arm in ARMS:
        for parent, item in result[arm].items():
            if parent=='Baseline':
                continue
            g=item['groups']['All']
            rows.append((arm.upper(),parent,*(show(g['metrics'][k]) for k in SUMMARY_NAMES),
                         *(show(g['delta'][k],True) for k in SUMMARY_NAMES),
                         show(g['collision']),show(g['delta_collision'],True),
                         f"{len(item['dual_positive_seeds'])}/3"))
    original_c.table(lines,['模型','叠加对象','F1 %','AP %','Recall %','ΔF1','ΔAP','ΔRecall','碰撞 %','Δ碰撞','双升种子'],rows)
    lines.extend(['','### 组合逐种子',''])
    original_c.table(lines,['Seed','模型','叠加对象','F1 %','AP %','Recall %','ΔF1','ΔAP','ΔRecall','Δ碰撞'],
       [(seed,arm.upper(),parent,*(original_c.rate(g['arm'][k]) for k in SUMMARY_NAMES),
         *(original_c.rate(g['delta'][k],True) for k in SUMMARY_NAMES),original_c.rate(g['delta_collision'],True))
        for seed, report in zip(SEEDS,reports) for arm in ARMS for parent,item in report[arm].items()
        if parent!='Baseline' for g in [item['All']]])
    lines.extend(['','## 校准与选模记录','',
                  '内层均衡目标为 (F1 + AP)/2，两项都至少持平内层恒等变换。'
                  'C8 按类别真实支持与预测调用比构造决策偏移，以 32 条先验伪计数收缩，并限制对数偏移。',
                  'C9 从第 10 轮起每步更新 EMA，只在 EMA 轮次选 checkpoint。前 9 轮的 warm-val 用于记录进度。',''])
    original_c.table(lines,['Seed','候选','T','αE','απ','η','β','决策强度','内层 ΔF1','内层 ΔAP'],
       [(seed,arm.upper(),*item['params'],original_c.rate(item['delta_F1'],True),original_c.rate(item['delta_AP'],True))
        for seed,cal in zip(SEEDS,calibration) for arm,item in cal['methods'].items()])
    lines.extend(['',f"最高单路平均 F1 为 {best.upper()}。"
                     f"基线三种子双升候选为 {', '.join(a.upper() for a in full_baseline_dual) or '无'}。"
                     f"同时通过 A*+B12 叠加要求的候选为 {', '.join(a.upper() for a in winners) or '无'}。"])
    payload=dict(seeds=SEEDS,protocol='fast',per_seed={str(s):r for s,r in zip(SEEDS,reports)},aggregate=result,
                 calibration={str(s):r for s,r in zip(SEEDS,calibration)},best_standalone_mean_f1=best,
                 standalone_dual_positive=full_baseline_dual,promotion=winners,
                 c9_training={str(s):read(OUTPUT/'c9'/f'seed-{s}'/'metrics.json') for s in SEEDS})
    anchors.finish_reports(OUTPUT,'leaderboard',lines,payload)
    for arm in ARMS:
        say(arm + ' three-seed ' + json.dumps(result[arm]['Baseline']['groups']['All'],allow_nan=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--calibrate-only',action='store_true',help='Run the three frozen cold calibrations and previews')
    mode.add_argument('--run-all',action='store_true')
    args=parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error('Stage 5B requires native CUDA BF16')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=4):
        rows,collate,split_fn,compute=data()
        splits={s:locked_split(rows,split_fn,s) for s in SEEDS}
        calibration=[calibrate_one(seed,splits[seed][0],splits[seed][4],collate) for seed in SEEDS]
        inputs=LockedOuterInputs(rows,collate)
        reports=[]
        for seed,cal in zip(SEEDS,calibration):
            out=OUTPUT/'outer-inputs'/f'seed-{seed}'/'previews.json'
            if out.exists():
                existing=read(out)
                if existing['calibration_sha256']!=sha(OUTPUT/'inner'/f'seed-{seed}'/'calibration.json'):
                    raise ValueError('Outer previews use an unrelated calibration')
                reports.append(existing['methods'])
                continue
            parts=splits[seed][0]
            outer=inputs.prepare(seed,splits[seed])
            result,_=standalone_calibration(seed,parts[2],outer,cal)
            write(out,dict(calibration_sha256=sha(OUTPUT/'inner'/f'seed-{seed}'/'calibration.json'),methods=result))
            reports.append(result)
            del outer
        say('All zero-training calibrations and previews complete')
        if args.calibrate_only:
            return
        for seed,report in zip(SEEDS,reports):
            parts=splits[seed][0]
            outer=inputs.prepare(seed,splits[seed])
            report['c9']=run_c9(seed,parts,collate,compute,outer)
            del outer
        leaderboard(calibration,reports)


if __name__=='__main__':
    main()

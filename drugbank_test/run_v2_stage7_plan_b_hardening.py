"""Stage 7 B12 mechanism ablations, continuous gate, and C13 family audit."""

import argparse
import hashlib
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.metrics import average_precision_score, f1_score, recall_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

import run_v2_race_b_v3 as b12
import run_v2_stage5a_summary as stage5a
import run_v2_stage5d_summary as stage5d
import run_v2_stage6_unified_ours as stage6
from audit_cross_model_chemical import chemistry, drug_ids
from run_v2_existence_probes import data, read, row_groups, sha
from run_v2_race_b import FAST_BUDGET, FAST_OUTPUT, MODEL_ARGS, SUMMARY_NAMES, locked_split, run_batches, say, slice_score
from run_v2_race_c import SLICES
from run_v2_race_c_v2 import OUTPUT as PREVIOUS
from run_v2_race_c_v2 import LockedOuterInputs, checked_inner, exact_macro, show, store_npz
from run_v2_race_c_v3 import save_json
from train_ddi86 import HDN_DDI
from train_inner_coldval_backbones import hash_index


OUTPUT = FAST_OUTPUT.with_name('stage7_hardening')
ARMS = ('b12_naive', 'b12_nodrop')
SEEDS = stage6.SEEDS
CLASSES = stage6.CLASSES
SIGMOID_GRID = dict(w_min=(.15,.30,.45,.50), w_max=(.50,.70,.85,.90), s0=(.35,.45,.55), k=(6,10,15))
FAMILY = ('c13_binary','c13_agnostic','c13_freq_only','c13_full')
SETUP = 'same seed and original B12 optimizer, backbone, decoder, and archived outer-train target transform'


class AblationHDN(b12.AnchorHDN):
    def __init__(self, arm, assets):
        if arm == 'b12_nodrop':
            super().__init__('b12', assets)
        else:
            HDN_DDI.__init__(self, **MODEL_ARGS)
            self.register_buffer('target', assets.true_target, persistent=False)
            self.register_buffer('target_available', assets.usable_target, persistent=False)
            self.bio_gate = nn.Parameter(torch.zeros(6))
        self.arm = arm

    def readout(self, h, t, cross, *, joined):
        ids = torch.cat((h.drug_index, t.drug_index))
        virtual, _ = self.joined_messages(h,t,cross) if joined else self.separate_messages(h,t,cross)
        raw = torch.stack(virtual, dim=1)
        true = self.target[ids].detach()
        observed = self.target_available[ids]
        gain = b12.GATE_LIMIT * self.bio_gate.tanh()[None,:,None]
        if self.arm == 'b12_nodrop':
            chem = self.chem(self.morgan[ids])
            predicted = self.bio_predict(torch.cat((raw,chem[:,None].expand_as(raw)),dim=-1))
            signal = torch.where(observed[:,None,None],true[:,None],predicted)
            visible = observed[:,None,None].expand(len(ids),raw.shape[1],1).to(raw.dtype)
            confidence = self.confidence(torch.cat((raw,predicted,visible),dim=-1)).sigmoid()
            residual = gain * confidence * F.dropout(signal,p=b12.DROP,training=self.training)
        else:
            residual = gain * true[:,None]
        out = raw + residual
        b = h.graph_count
        zero = raw.new_zeros((), dtype=torch.float32)
        record = torch.stack((zero, observed.float().sum(), zero))
        return out[:b], out[b:], record


def smoke(model, indexed):
    info = {}
    batch = indexed.batch(torch.arange(32))
    for mixed in (False, True):
        model.train().zero_grad(set_to_none=True)
        h,t,cross,y = (v.cuda() for v in batch)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):
            z, state = model.train_scores(h,t,cross)
            loss = F.cross_entropy(z.float(),y)
        loss.backward()
        valid = torch.isfinite(loss).item() and all(torch.isfinite(p.grad).all().item()
                       for p in model.parameters() if p.grad is not None)
        if not valid or state[0].item() != 0 or state[2].item() != 0 or not torch.any(model.bio_gate.grad).item():
            raise ValueError('Ablation smoke did not pass the objective and gradient assertions')
        info['bf16' if mixed else 'fp32'] = dict(loss=loss.item(), finite_gradients=True,
                                                  alignment=state[0].item(), dropped=state[2].item())
    return info


def train_ablation(arm, outer, assets, collate, compute):
    train,warm,test = outer[0]
    seed=42
    out=OUTPUT/'b12-ablations'/arm/'seed-42'
    out.mkdir(parents=True,exist_ok=True)
    archived=b12.folder_for('b12',seed)
    target_audit=read(archived/'target-audit.json')
    source=read(archived/'config.json')
    if (source['split_sha256'] != outer[4] or sha(archived/'split.json') != outer[4]
            or any(source[k] != v for k,v in FAST_BUDGET.items())
            or set(target_audit['fit_drug_ids']) != drug_ids(train)
            or set(target_audit['fit_drug_ids']) & (drug_ids(test)-drug_ids(train))
            or target_audit['fit_cold_drug_overlap'] != 0
            or torch.count_nonzero(assets.true_target[~assets.usable_target]).item()):
        raise ValueError('Ablation must reuse the frozen outer-train B12 inputs and protocol')
    b12.set_seed(seed)
    model=AblationHDN(arm,assets).cuda()
    tr,wa,te=(b12.AnchorRows(r,collate) for r in (train,warm,test))
    cfg=dict(arm=arm,seed=seed,split_sha256=outer[4],**FAST_BUDGET,protocol='fast',
             data=SETUP,train_rows_sha256=hash_index(train), model_args=MODEL_ARGS,
             bf16_training=True, fp32_eval=True, tf32=False, modality_dropout=0., alignment_weight=0.,
             elementwise_feature_dropout=b12.DROP if arm=='b12_nodrop' else 0.,
             confidence=arm=='b12_nodrop', missing_signal='structural prediction' if arm=='b12_nodrop' else 'zero',
             parameters=sum(p.numel() for p in model.parameters()), training_implementation_sha256=TRAIN_CODE,
             target_transform_sha256=sha(archived/'target-transform.npz'),
             target_audit_sha256=sha(archived/'target-audit.json'), outer_cold_target_fit_overlap=0,
             reused_training_sources={name:sha(Path(__file__).with_name(name)) for name in
                                      ('run_v2_race_b_v3.py','run_v2_race_b.py','layers.py','models.py')})
    split_file=out/'split.json'
    if not split_file.exists():
        with split_file.open('xb') as handle:
            handle.write(outer[3])
    if sha(split_file)!=outer[4]:
        raise ValueError('Input split and persisted ablation split differ')
    resume=(out/'config.json').exists()
    save_json(out/'config.json',cfg,identical=True)
    if (out/'metrics.json').exists():
        done=read(out/'metrics.json')
        if done['scores_sha256']!=sha(out/'test-scores.npz'):
            raise ValueError('Completed ablation scores changed')
        return
    if not (out/'smoke.json').exists():
        save_json(out/'smoke.json',smoke(model,tr))
        # Reset both initialization and RNG after the checks.
        b12.set_seed(seed)
        model=AblationHDN(arm,assets).cuda()
    say(f'{arm} seed-42 start ({cfg["parameters"]} parameters)')
    best,val,stopped,history=b12.fit(arm,seed,model,tr,wa,None,out,compute,resume)
    with ThreadPoolExecutor(max_workers=2) as executor:
        validation=run_batches(model,wa,wa.loader(FAST_BUDGET['evaluation_batch_size']),executor,save_logits=True)
        evaluated=run_batches(model,te,te.loader(FAST_BUDGET['evaluation_batch_size']),executor,save_logits=True)
    _, p, y=b12.write_scores(out,'validation',warm,validation)
    np.testing.assert_allclose(compute(p,y)['F1'],val['F1'],rtol=0,atol=1e-4)
    loss,p,y=b12.write_scores(out,'test',test,evaluated)
    result=dict(arm=arm,seed=seed,split_sha256=outer[4],best_epoch=best,actual_epochs=len(history),
                patience_trigger_epoch=stopped,warm=val,test=dict(loss=loss,**compute(p,y)),
                train_validation_seconds=sum(r['seconds'] for r in history),scores_sha256=sha(out/'test-scores.npz'))
    save_json(out/'metrics.json',result)
    say(f'{arm} complete '+json.dumps(result,allow_nan=False))


TRAIN_CODE = hashlib.sha256(''.join(inspect.getsource(fn) for fn in (AblationHDN,smoke,train_ablation)).encode()).hexdigest()


def train_b12_ablations(arm=None):
    stage6.setup_cuda()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        rows,collate,split,compute=data()
        outer=locked_split(rows,split,42)
        assets=LockedOuterInputs(rows,collate).archived_assets(42,outer[0][0])
        for name in ARMS if arm is None else (arm,):
            train_ablation(name,outer,assets,collate,compute)


def inner_objective(y):
    support=np.bincount(y,minlength=CLASSES)
    groups=[(c,np.flatnonzero(y==c)) for c in np.flatnonzero(support)]

    def measure(p):
        f1,ap=exact_macro(p,y,groups,support)
        return dict(F1=f1,AUPR=ap,objective=(f1+ap)/2.)

    return measure


def sigmoid_fuse(base,votes,active,smax,params):
    lo,hi,center,slope=params
    if not 0 <= lo <= hi <= 1 or slope <= 0:
        raise ValueError('Sigmoid gate must be bounded and monotone')
    weights=np.where(active, lo+(hi-lo)*expit(slope*(smax-center)),0.)
    return stage5a.fuse(base,votes,active,weights[active,None]),weights


def fit_sigmoid(seed,outer):
    (train,_,valid),_,lock=stage6.locked_inner(seed,outer)
    folder=stage6.OUTPUT/'inner-b12'/f'seed-{seed}'
    scores=folder/'inner-b12-cold-val-scores.npz'
    archive=read(folder/'calibration.json')
    source=archive['source']
    if (sha(scores)!=source['inner_scores_sha256'] or sha(folder/'best.pt')!=source['checkpoint_sha256']
            or lock['sha256']!=source['inner_split_sha256'] or hash_index(train)!=source['fit_row_sha256']):
        raise ValueError('Sigmoid calibration does not have the stage 6 inner B12 source')
    with np.load(scores,allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['row'],valid.index)
        np.testing.assert_array_equal(saved['y'],valid.Y)
        if str(saved['checkpoint_sha256'])!=source['checkpoint_sha256']:
            raise ValueError('Wrong inner B12 checkpoints')
        p=saved['p']
    known=drug_ids(train)
    eligible=valid.ID1.isin(known)^valid.ID2.isin(known)
    query=valid.loc[eligible]
    if hash_index(query)!=archive['calibration_rows_sha256']:
        raise ValueError('Sigmoid and piecewise validation rows differ')
    fps,_=chemistry(known|drug_ids(query))
    votes,active,smax=stage6.directed_votes(train,query,fps)
    counts=stage5d.known_partner_counts(train,query)
    prior=archive['selected']['prior']
    base=stage6.role_probability(p[eligible.to_numpy()],counts,prior)
    measure=inner_objective(query.Y.to_numpy())
    trials=[]
    for params in product(*SIGMOID_GRID.values()):
        if params[0]>params[1]:
            continue
        candidate,_=sigmoid_fuse(base,votes,active,smax,params)
        trials.append(dict(params=list(params),**measure(candidate)))
    selected=max(trials,key=lambda item:item['objective'])
    stage6_gate=archive['selected']['retrieval_weights_G3_G2_G1']
    piecewise,_=stage6.adaptive_fuse(base,votes,active,smax,stage6_gate)
    record=dict(seed=seed,prior=prior, selected=selected,trials=trials,grid={k:list(v) for k,v in SIGMOID_GRID.items()},
                source=source, source_piecewise_calibration_sha256=sha(folder/'calibration.json'),
                calibration_rows_sha256=hash_index(query),eligible_cold_rows=len(query),
                piecewise_inner=measure(piecewise), rule=stage6.RULE,outer_test_used_for_selection=False)
    say(f'Sigmoid seed {seed} '+json.dumps(selected,allow_nan=False))
    return record


def agnostic_counts(train,query):
    known=drug_ids(train)
    h,t=query.ID1.isin(known).to_numpy(),query.ID2.isin(known).to_numpy()
    if not np.all(h^t) or not train.index.intersection(query.index).empty:
        raise ValueError('Role-agnostic prior requires disjoint single-cold rows')
    counts=train.groupby(['ID1','Y']).size().unstack(fill_value=0)
    counts=counts.add(train.groupby(['ID2','Y']).size().unstack(fill_value=0),fill_value=0)
    counts=counts.reindex(columns=np.arange(CLASSES),fill_value=0)
    return counts.reindex(np.where(h,query.ID1,query.ID2)).to_numpy(dtype=np.int64)


def family_grid():
    yield stage5d.IDENTITY
    yield from ((0.,.50,beta) for beta in stage5d.BETAS if beta)
    yield from product(stage5d.ALPHAS[1:],stage5d.EPSILONS,stage5d.BETAS)


def fit_family(seed,outer):
    train,query,_,folder,audit=checked_inner(seed,outer[0],outer[4])
    logits_folder=PREVIOUS/'inner'/f'seed-{seed}'
    logits_path=logits_folder/'scores.npz'
    archive=read(logits_folder/'calibration.json')
    source_hash=sha(logits_path)
    if archive['provenance']!=audit or archive['inner_logits_sha256']!=source_hash:
        raise ValueError('C13 family must use the established inner CE model')
    with np.load(logits_path,allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['row'],query.index)
        np.testing.assert_array_equal(saved['y'],query.Y)
        if str(saved['checkpoint_sha256'])!=sha(folder/'best.pt'):
            raise ValueError('C13 inner CE archive uses a different model')
        logits=saved['logits'].astype(np.float64)
    measure=inner_objective(query.Y.to_numpy())
    base=measure(softmax(logits,axis=1))
    models={}
    counts={}
    for name in ('role','agnostic'):
        n=(stage5d.known_partner_counts if name=='role' else agnostic_counts)(train,query)
        counts[name]=[]
        for params in family_grid():
            v=base if params==stage5d.IDENTITY else measure(softmax(logits+stage5d.shift(n,*params),axis=1))
            f1,ap=v['F1'],v['AUPR']
            ok=f1>=base['F1']-stage5d.TOL and ap>=base['AUPR']-stage5d.TOL
            counts[name].append(dict(params=list(params),**v,eligible=ok,
                                     delta_F1=f1-base['F1'],delta_AUPR=ap-base['AUPR']))
    for name in FAMILY:
        trials=counts['agnostic' if name=='c13_agnostic' else 'role']
        if name=='c13_binary':
            trials=[r for r in trials if r['params'][0]==0.]
        elif name=='c13_freq_only':
            trials=[r for r in trials if r['params'][2]==0.]
        best=trials[0]
        for candidate in trials[1:]:
            if candidate['eligible'] and 2*candidate['objective']>2*best['objective']+stage5d.TOL:
                best=candidate
        models[name]=dict(selected=best,trials=trials)
    stage5d_lock=stage5d.OUTPUT/'calibration'/f'seed-{seed}.json'
    archived=read(stage5d_lock)['selected']
    selected=models['c13_full']['selected']
    np.testing.assert_array_equal(selected['params'],[archived[k] for k in ('alpha','epsilon','beta')])
    np.testing.assert_array_equal([selected[k] for k in ('F1','AUPR')],[archived[k] for k in ('F1','AUPR')])
    say(f'C13 family seed {seed} '+json.dumps({k:v['selected']['params'] for k,v in models.items()}))
    return dict(seed=seed,provenance=audit,inner_logits_sha256=source_hash,stage5d_lock_sha256=sha(stage5d_lock),
                identity=base,models=models,outer_test_used_for_selection=False,
                rule='Stage 5D mean F1/AP with both at least identity; ties retain the first trial')


def exact_export(path,test,p,digest,expected,**extras):
    store_npz(path,row=test.index.to_numpy(),y=test.Y.to_numpy(),p=p,split_sha256=digest,**extras)
    saved=stage5a.load_scores(path,test)
    np.testing.assert_array_equal(saved,p)
    with np.load(path,allow_pickle=False) as event:
        if str(event['split_sha256'])!=digest:
            raise ValueError('Export uses an unrelated split')
        for key,value in extras.items():
            np.testing.assert_array_equal(event[key],value)
    return checked_metrics(path,test,saved,expected)


def checked_metrics(path,rows,p,expected):
    y=rows.Y.to_numpy()
    events=np.unique(y)
    pred=p.argmax(1)
    independently=dict(
        F1=float(f1_score(y,pred,labels=events,average='macro',zero_division=0)),
        AUPR=float(average_precision_score(y[:,None]==events,p[:,events],average='macro')),
        macro_recall=float(recall_score(y,pred,labels=events,average='macro',zero_division=0)))
    error=max(abs(independently[m]-expected[m]) for m in SUMMARY_NAMES)
    if error!=0.:
        raise ValueError(f'Independent recomputation error {error} for {path}')
    return dict(path=str(path),sha256=sha(path),max_absolute_metric_error=error)


def sliced(p,test,ref):
    return slice_score(p,test.Y.to_numpy(),ref['frame'],ref['classes'])


def read_stage6_scores(name,seed,outer,previous):
    path=stage6.OUTPUT/'scores'/name/f'seed-{seed}'/'test-scores.npz'
    record=previous['scores'][name]
    if sha(path)!=record['sha256'] or previous['split_sha256']!=outer[4]:
        raise ValueError(f'Stage 6 reference changed for {name} seed {seed}')
    return stage5a.load_scores(path,outer[0][2])


def outer_zero_train(seed,outer,ref,fps,sigmoid,family,previous):
    train,_,test=outer[0]
    digest=outer[4]
    votes,active,smax=stage6.directed_votes(train,test,fps)
    np.testing.assert_array_equal(active,ref['active'])
    np.testing.assert_allclose(votes,ref['votes'],atol=1e-15,rtol=0)
    votes=ref['votes']
    base, bio=(ref['parent'][k] for k in ('Baseline','+B12'))
    counts=stage5d.known_partner_counts(train,test)
    combined=stage6.role_probability(bio,counts,sigmoid['prior'])
    p,weights=sigmoid_fuse(combined,votes,active,smax,sigmoid['selected']['params'])
    p_sigmoid=sliced(p,test,ref)
    root=OUTPUT/'zero-train'/f'seed-{seed}'
    export=exact_export(root/'sigmoid-test-scores.npz',test,p,digest,p_sigmoid['All'],
                        gate_weight=weights,same_partner_smax=smax,usable_retrieval=active)
    comparisons={}
    for name in ('Unified-Ours',*stage6.DOUBLES):
        p_compare=read_stage6_scores(name,seed,outer,previous)
        original=previous['models'][name]
        actual=sliced(p_compare,test,ref)
        np.testing.assert_equal(actual,original)
        comparisons[name]=stage5d.paired(p_sigmoid,actual)
    strict=all(all(comparisons[name]['All']['delta'][m]>0 for m in ('F1','AUPR')) for name in stage6.DOUBLES)
    no_c,c_weights=stage6.adaptive_fuse(bio,votes,active,smax,
        read(stage6.OUTPUT/'inner-b12'/f'seed-{seed}'/'calibration.json')['selected']['retrieval_weights_G3_G2_G1'])
    parents={'Baseline':ref['metrics']['Baseline'],'B12':ref['metrics']['+B12'],'Unified-No-C':sliced(no_c,test,ref)}
    counts_agnostic=agnostic_counts(train,test)
    variants={}
    for name,item in family['models'].items():
        params=item['selected']['params']
        n=counts_agnostic if name=='c13_agnostic' else counts
        p0=stage6.role_probability(base,n,params)
        pb=stage6.role_probability(bio,n,params)
        pu=stage5a.fuse(pb,votes,active,c_weights[active,None])
        variants[name]={}
        for key,prob in zip(parents,(p0,pb,pu)):
            scores=sliced(prob,test,ref)
            audited=exact_export(root/name/key/'test-scores.npz',test,prob,digest,scores['All'])
            variants[name][key]=dict(paired=stage5d.paired(scores,parents[key]),
                                     vs_fast_baseline=stage5d.paired(scores,parents['Baseline']),export=audited)
    return dict(seed=seed,split_sha256=digest,
                sigmoid=dict(arm=p_sigmoid,comparisons=comparisons,strict_dual_against_all_pairs=strict,
                             paired_vs_baseline=stage5d.paired(p_sigmoid,parents['Baseline']),export=export,
                             mean_gate_weight=float(weights.mean()),no_retrieval_rows=int((~active).sum())),
                family=dict(parents=parents,variants=variants))


def zero_train():
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        rows,_,split,_=data()
        locks={seed:locked_split(rows,split,seed) for seed in SEEDS}
        settings={}
        for seed,outer in locks.items():
            s=fit_sigmoid(seed,outer)
            c=fit_family(seed,outer)
            settings[seed]=(s,c)
            path=OUTPUT/'calibration'/f'seed-{seed}.json'
            path.parent.mkdir(parents=True,exist_ok=True)
            save_json(path,dict(sigmoid=s,family=c),identical=True)
        save_json(OUTPUT/'calibration-lock.json',{str(seed):sha(OUTPUT/'calibration'/f'seed-{seed}.json')
                                               for seed in SEEDS},identical=True)
        fps,sizes=chemistry(drug_ids(rows))
        archive=read(stage6.OUTPUT/'summary.json')['per_seed']
        for seed,outer in locks.items():
            ref=stage5d.references(seed,outer,fps,sizes)
            result=outer_zero_train(seed,outer,ref,fps,*settings[seed],archive[str(seed)])
            save_json(OUTPUT/'zero-train'/f'seed-{seed}'/'metrics.json',result,identical=True)
            say(f'Zero-training seed {seed} complete. Sigmoid F1/AP '+json.dumps(result['sigmoid']['arm']['All']))


def canonical_metrics(p,y):
    support=np.bincount(y,minlength=CLASSES)
    predicted=p.argmax(1)
    called=np.bincount(predicted,minlength=CLASSES)
    matched=np.bincount(y[y==predicted],minlength=CLASSES)
    observed=support>0
    return dict(F1=float((2*matched[observed]/(support+called)[observed]).mean()),
                AUPR=float(average_precision_score(y[:,None]==np.flatnonzero(observed),
                                                p[:,observed],average=None).mean()),
                macro_recall=float((matched[observed]/support[observed]).mean()))


def b12_ablation_report():
    rows,_,split,_=data()
    outer=locked_split(rows,split,42)
    train,warm,test=outer[0]
    digest=outer[4]
    fps,sizes=chemistry(drug_ids(rows))
    ref=stage5d.references(42,outer,fps,sizes)
    targets,_=stage6.raw_targets()
    coverage=read(b12.folder_for('b12',42)/'missing-target-slices.json')
    bare={'baseline_fast':ref['parent']['Baseline'],'b12':ref['parent']['+B12']}
    report,proofs,training={},{},{}
    for name in ARMS:
        folder=OUTPUT/'b12-ablations'/name/'seed-42'
        metrics=read(folder/'metrics.json')
        cfg=read(folder/'config.json')
        if (metrics['split_sha256']!=digest or cfg['train_rows_sha256']!=hash_index(train)
                or metrics['scores_sha256']!=sha(folder/'test-scores.npz')
                or cfg['target_transform_sha256']!=sha(b12.folder_for('b12',42)/'target-transform.npz')):
            raise ValueError('Ablation archive invalid for summary')
        proofs[name]={}
        for label,frame in [('test',test),('validation',warm)]:
            path=folder/f'{label}-scores.npz'
            p=stage5a.load_scores(path,frame)
            with np.load(path,allow_pickle=False) as saved:
                if saved['logits'].dtype!=np.float32 or p.dtype!=np.float32 or not np.isfinite(saved['logits']).all():
                    raise ValueError(f'Training ablation has invalid FP32 output: {path}')
            observed=canonical_metrics(p,frame.Y.to_numpy())
            proofs[name][label]=checked_metrics(path,frame,p,observed)
            if label=='test':
                np.testing.assert_array_equal([observed[k] for k in ('F1','AUPR')],
                                              [metrics['test'][k] for k in ('F1','AUPR')])
                bare[name]=p
        training[name]=dict(metrics, smoke=read(folder/'smoke.json'), parameters=cfg['parameters'])
    n=stage5d.known_partner_counts(train,test)
    fixed=stage6.FIXED[42]
    c=read(stage5d.OUTPUT/'calibration'/'seed-42.json')['selected']
    params=tuple(c[k] for k in ('alpha','epsilon','beta'))
    if params!=stage6.P_C13 or float(ref['weight'])!=fixed:
        raise ValueError('Ablation fusion uses a different pre-locked recipe')
    combo={name:stage5a.fuse(stage6.role_probability(p,n,params),ref['votes'],ref['active'],fixed)
           for name,p in bare.items()}
    previous=read(stage6.OUTPUT/'summary.json')['per_seed']['42']
    for name,old in [('baseline_fast','AC'),('b12','ABC-fixed')]:
        np.testing.assert_array_equal(combo[name],read_stage6_scores(old,42,outer,previous))
    for setting,probabilities in [('bare',bare),('C13_then_A',combo)]:
        report[setting]={}
        all_slices={name:sliced(values,test,ref) for name,values in probabilities.items()}
        for model,p in probabilities.items():
            masks=stage6.missing_targets(test,ref,p,targets,coverage)
            by_subgroup={'All':all_slices[model]['All'],'G3':all_slices[model]['G3']}
            for group in ('All','G3'):
                for flag in ('annotated','missing'):
                    cell=masks[group][flag]
                    by_subgroup[f'{group}-{flag}']=dict(cell['arm'],rows=cell['rows'],cold_drugs=cell['cold_drugs'],
                                                       classes=cell['classes'])
            report[setting][model]=dict(slices=all_slices[model],subgroups=by_subgroup,
                                        paired_vs_baseline=stage5d.paired(all_slices[model],all_slices['baseline_fast']),
                                        paired_vs_b12=stage5d.paired(all_slices[model],all_slices['b12']))
            if setting=='C13_then_A':
                path=OUTPUT/'b12-ablations'/'C13_then_A'/model/'seed-42'/'test-scores.npz'
                proofs.setdefault(model,{})[setting]=exact_export(path,test,p,digest,by_subgroup['All'])
        for cell in report[setting].values():
            for group,observed in cell['subgroups'].items():
                for key in ('baseline_fast','b12'):
                    target=report[setting][key]['subgroups'][group]
                    observed[f'delta_vs_{key}']={m:observed[m]-target[m] for m in SUMMARY_NAMES}
    return dict(seed=42,split=digest,models=report,training=training,exports=proofs,
                fusion=dict(prior=list(params),fixed_weight=fixed))


def aggregate_reports(zero,ablation):
    sigmoid={}
    for candidate in ('Unified-Ours',*stage6.DOUBLES):
        pairs=[zero[seed]['sigmoid']['comparisons'][candidate] for seed in SEEDS]
        sigmoid[candidate]=dict(aggregate=stage5d.summarize(pairs),
            dual_positive_seeds=[seed for seed,item in zip(SEEDS,pairs)
                                 if all(item['All']['delta'][m]>0 for m in ('F1','AUPR'))])
    by_variant={}
    for variant in FAMILY:
        by_variant[variant]={}
        for parent in ('Baseline','B12','Unified-No-C'):
            pairs=[zero[seed]['family']['variants'][variant][parent]['paired'] for seed in SEEDS]
            by_variant[variant][parent]=dict(aggregate=stage5d.summarize(pairs),
                dual_positive_seeds=[seed for seed,item in zip(SEEDS,pairs)
                                     if all(item['All']['delta'][m]>0 for m in ('F1','AUPR'))])
    family_dual={}
    for parent in ('Baseline','B12','Unified-No-C'):
        family_dual[parent]={}
        for contender in FAMILY[:-1]:
            rows=[]
            for seed in SEEDS:
                models=zero[seed]['family']['variants']
                rows.append({m:models['c13_full'][parent]['paired']['All']['arm'][m]-
                             models[contender][parent]['paired']['All']['arm'][m] for m in SUMMARY_NAMES})
            family_dual[parent][contender]=dict(mean_delta={m:stage5a.mean_sd([r[m] for r in rows]) for m in SUMMARY_NAMES},
                    full_dual_positive_seeds=[seed for seed,item in zip(SEEDS,rows)
                                              if all(item[m]>0 for m in ('F1','AUPR'))])
    audits=[z['sigmoid']['export'] for z in zero.values()]
    audits.extend(item['export'] for z in zero.values() for m in z['family']['variants'].values() for item in m.values())
    audits.extend(item for metrics in ablation['exports'].values() for item in metrics.values())
    actual={str(path.resolve()) for path in OUTPUT.rglob('*.npz')}
    expected={str(Path(item['path']).resolve()) for item in audits}
    if expected!=actual or any(item['max_absolute_metric_error']!=0. for item in audits):
        raise ValueError('Not every newly exported NPZ was independently verified')
    for proof in audits:
        if sha(Path(proof['path']))!=proof['sha256']:
            raise ValueError('Score file differs from its independent verification')
    return dict(seeds=list(SEEDS),per_seed={str(s):v for s,v in zero.items()},
                sigmoid=dict(against=sigmoid,strict_dual_against_all_pairs=[s for s in SEEDS if
                            zero[s]['sigmoid']['strict_dual_against_all_pairs']]),
                family=dict(aggregate=by_variant,full_vs_variants=family_dual),
                ablations=ablation,verification=dict(new_npz_count=len(audits),max_absolute_metric_error=0.,
                                                     sources=audits))


def render(report):
    def row(items):
        return '| '+' | '.join(map(str,items))+' |'

    def table(columns,items):
        return [row(columns),row(['---']*len(columns)),*(row(r) for r in items)]

    def pct(x,sign=False):
        return format(100*x,'+.2f' if sign else '.2f')

    def paired_row(name,cell,pooled):
        if pooled:
            return [name,*(show(cell['arm'][m]) for m in SUMMARY_NAMES),
                    *(show(cell['delta'][m],True) for m in SUMMARY_NAMES)]
        return [name,*(pct(cell['arm'][m]) for m in SUMMARY_NAMES),
                *(pct(cell['delta'][m],True) for m in SUMMARY_NAMES)]

    headers=['配置','F1 %','AP %','Recall %','ΔF1','ΔAP','ΔRecall']
    lines=['# 阶段 7 · 方案 B 审稿补强','',
           '指标为百分比，配对差以百分点计，± 为样本标准差。'
           ' Sigmoid 复用阶段 6 的 C13 参数，仅重新校准检索门控。'
           ' C13 家族统一使用阶段 6 分段检索门控，先重加权 B12 再混合 A*。','',
           '## 一、连续门控','']
    compare=report['sigmoid']['against']
    lines.extend(table(['对照','F1 %','AP %','Recall %','ΔF1','ΔAP','ΔRecall','双升种子'],
                       ([*paired_row(k,value['aggregate']['All'],True),value['dual_positive_seeds']]
                        for k,value in compare.items())))
    lines.extend(['', f"Sigmoid 同时严格超过全部两两组合的种子 {report['sigmoid']['strict_dual_against_all_pairs']}。",''])
    lines.extend(table(['种子','对照',*headers[1:]],
                       ([seed,*paired_row(name,values['All'],False)]
                        for seed,item in report['per_seed'].items() for name,values in item['sigmoid']['comparisons'].items())))
    lines.extend(['','### 内层选点',''])
    selections={s:read(OUTPUT/'calibration'/f'seed-{s}.json') for s in SEEDS}
    lines.extend(table(['种子','w_min / w_max / s0 / k','Sigmoid 内层 F1 / AP','分段内层 F1 / AP'],
                       ([s,a['selected']['params'],f"{pct(a['selected']['F1'])} / {pct(a['selected']['AUPR'])}",
                         f"{pct(a['piecewise_inner']['F1'])} / {pct(a['piecewise_inner']['AUPR'])}"]
                         for s in SEEDS for a in (selections[s]['sigmoid'],))))
    lines.extend(['','## 二、C13 家族','',
                  '对照分别为 baseline_fast、原版 B12 和 B12 加固定分段检索门控。最后一组对照的角色先验为空。',''])
    family=report['family']['aggregate']
    parents=('Baseline','B12','Unified-No-C')
    lines.extend(table(['对照','切片',*headers],
                       ([parent,g,*paired_row(name,family[name][parent]['aggregate'][g],True)]
                        for parent in parents for g in ('All','Head','Middle','Tail','G3') for name in FAMILY)))
    lines.extend(['','### 逐种子全量及内层参数',''])
    lines.extend(table(['种子','对照','α / ε / β',*headers],
                       ([s,parent,selections[s]['family']['models'][name]['selected']['params'],
                         *paired_row(name,report['per_seed'][str(s)]['family']['variants'][name][parent]['paired']['All'],False)]
                        for s in SEEDS for parent in parents for name in FAMILY)))
    lines.extend(['','### 完整 C13 相对同族变体',''])
    lines.extend(table(['配置','对照变体','ΔF1','ΔAP','完整 C13 双升种子'],
                       ([parent,name,show(v['mean_delta']['F1'],True),show(v['mean_delta']['AUPR'],True),
                         v['full_dual_positive_seeds']]
                        for parent,others in report['family']['full_vs_variants'].items() for name,v in others.items())))
    lines.extend(['','## 三、B12 机制消融','',
                  'seed-42 固定训练预算。朴素融合使用每层静态零初始门控及观测靶点，缺失向量为零。'
                  ' NODROP 保留预测与置信度层以及元素级 dropout，关闭整药模态丢弃和显式对齐监督。',''])
    lines.extend(table(['配置','最佳 / 实际轮数','参数'],([k,f"{m['best_epoch']} / {m['actual_epochs']}",m['parameters']]
                       for k,m in report['ablations']['training'].items())))
    for mode,models in report['ablations']['models'].items():
        lines.extend(['', '### 原始读出' if mode=='bare' else '### 先 C13 后 A* 的固定权重组合',''])
        lines.extend(table(['切片','配置','F1 %','AP %','Recall %','ΔF1 vs 基线','ΔAP vs 基线','ΔF1 vs B12','ΔAP vs B12'],
                    ([g,name,*(pct(cell[m]) for m in SUMMARY_NAMES),
                      *(pct(cell[f'delta_vs_{anchor}'][m],True) for anchor in ('baseline_fast','b12') for m in ('F1','AUPR'))]
                     for g in models['b12']['subgroups'] for name,res in models.items()
                     for cell in (res['subgroups'][g],))))
    proofs=report['verification']
    lines.extend(['',f"独立复算覆盖 {proofs['new_npz_count']} 份新增 NPZ，F1、AP、Recall 最大绝对差 "
                     f"{proofs['max_absolute_metric_error']:.1f}。"])
    return '\n'.join(lines)+'\n'


def report_main():
    torch.set_num_threads(4)
    lock=read(OUTPUT/'calibration-lock.json')
    for seed,expected in lock.items():
        if sha(OUTPUT/'calibration'/f'seed-{seed}.json')!=expected:
            raise ValueError('A zero-training calibration was changed after lock')
    zero={seed:read(OUTPUT/'zero-train'/f'seed-{seed}'/'metrics.json') for seed in SEEDS}
    with threadpool_limits(limits=4):
        ablation=b12_ablation_report()
    report=aggregate_reports(zero,ablation)
    save_json(OUTPUT/'summary.json',report)
    pending=OUTPUT/'summary.pending.md'
    pending.write_text(render(report),encoding='utf-8')
    pending.replace(OUTPUT/'summary.md')
    say(f'Stage 7 complete {OUTPUT}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train-ablations',action='store_true')
    mode.add_argument('--zero-train',action='store_true')
    mode.add_argument('--report',action='store_true')
    mode.add_argument('--run-all',action='store_true')
    parser.add_argument('--arm',choices=ARMS)
    args=parser.parse_args()
    if args.train_ablations:
        train_b12_ablations(args.arm)
    elif args.arm is not None:
        parser.error('--arm requires --train-ablations')
    elif args.zero_train:
        zero_train()
    elif args.report:
        report_main()
    else:
        train_b12_ablations()
        zero_train()
        report_main()


if __name__=='__main__':
    main()

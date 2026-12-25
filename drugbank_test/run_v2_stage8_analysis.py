"""Read-only Stage 8 analysis of the locked DrugBank-86 experiments."""

import argparse
import json
import pickle
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from rdkit import DataStructs
from scipy.special import expit, softmax
from sklearn.manifold import TSNE
from sklearn.metrics import (
    average_precision_score, davies_bouldin_score, f1_score, precision_score,
    roc_auc_score, silhouette_score,
)
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import run_v2_race_b_v3 as b12
import run_v2_stage5a_summary as stage5a
import run_v2_stage5d_summary as stage5d
import run_v2_stage6_unified_ours as stage6
import run_v2_stage7_plan_b_hardening as stage7
from run_v2_existence_probes import data, distribution_metrics, read, row_groups, sha
from run_v2_race_b import FAST_BUDGET, IndexedRows, locked_split, prefetch, say, slice_score
from run_v2_race_c_v2 import OUTPUT as STAGE5B
from run_v2_race_c_v2 import LockedOuterInputs, checkpoint_model, exact_macro
from run_v2_race_c_v3 import save_json
from train_ddi86 import GRAPH_CACHE, SA_DDI


OUTPUT = stage6.OUTPUT.with_name('stage8_analysis')
SEEDS = stage6.SEEDS
MODELS = (*stage6.MODELS[:-1], 'Sigmoid')
EVENTS = np.arange(86)
BINS = np.array([0., .25, .35, .45, .55, .70, 1.])
ALPHAS = (0., .2, .4, .6, .8, 1., 1.2, 1.5, 2.)
CENTERS = (.25, .35, .45, .50, .55, .60, .65, .75)
SLOPES = (4, 8, 12, 16, 20, 25)
FLOW = ('Baseline', 'B', 'BC', 'ABC-fixed', 'Sigmoid')
PATHOLOGY = ('Baseline', 'A', 'B', 'C', 'BC', 'Sigmoid')
REAL = ('Baseline', 'B', 'BC', 'Sigmoid')
MISSING = ('Baseline', 'Naive', 'NoDrop', 'B', 'Sigmoid')
KEYS = ('F1', 'AUPR', 'macro_recall')


def csv_table(name, rows):
    path = OUTPUT/'tables'/f'{name}.csv'
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')


def stats(values):
    return stage5a.mean_sd(values)


def group_stats(rows, by, metrics):
    results = []
    for values, frame in pd.DataFrame(rows).groupby(list(by), sort=False, dropna=False):
        if not isinstance(values,tuple):
            values=(values,)
        subset = {m: stats(frame[m].dropna().tolist()) for m in metrics}
        results.append(dict(zip(by, values), metrics=subset))
    return results


def archive_scores(path, frame, checksum):
    if sha(path) != checksum:
        raise ValueError(f'Archived probability checksum changed for {path}')
    return stage5a.load_scores(path, frame)


def calibrations(seed, outer, stage7_report):
    path = stage7.OUTPUT/'calibration'/f'seed-{seed}.json'
    if sha(path) != read(stage7.OUTPUT/'calibration-lock.json')[str(seed)]:
        raise ValueError('Stage 7 calibration file differs from the lock')
    locked = read(path)['sigmoid']
    proof = stage7_report['per_seed'][str(seed)]['sigmoid']['export']
    if stage7_report['per_seed'][str(seed)]['split_sha256'] != outer[4] or locked['outer_test_used_for_selection']:
        raise ValueError('Stage 7 uses an unexpected outer split or selection rule')
    return locked['prior'], locked['selected']['params'], proof


def reversed_frame(test):
    return test.assign(ID1=test.ID2, ID2=test.ID1)


def build_probs(seed, outer, ref, fps, prior, gate, reverse=False):
    train, _, test = outer[0]
    counts = stage5d.known_partner_counts(train, reversed_frame(test) if reverse else test)
    vote, active, smax = stage6.directed_votes(train, reversed_frame(test) if reverse else test, fps)
    if reverse:
        path = STAGE5B/'outer-inputs'/f'seed-{seed}'/'reverse-logits.npz'
        sources = [sha(b12.folder_for(arm,seed)/'best.pt') for arm in ('baseline','b12')]
        with np.load(path, allow_pickle=False) as scores:
            np.testing.assert_array_equal(scores['row'],test.index)
            np.testing.assert_array_equal(scores['checkpoint_sha256'], sources)
            if str(scores['split_sha256']) != outer[4]:
                raise ValueError('Reverse inference belongs to a different split')
            base = softmax(scores['baseline_reverse'].astype(np.float64),axis=1)
            b = softmax(scores['b12_reverse'].astype(np.float64),axis=1)
    else:
        base, b = (ref['parent'][k] for k in ('Baseline','+B12'))
        np.testing.assert_array_equal(active, ref['active'])
        np.testing.assert_allclose(vote, ref['votes'], rtol=0, atol=1e-15)
        vote = ref['votes']
    c, bc = (stage6.role_probability(p, counts, stage6.P_C13) for p in (base, b))
    mix = lambda p: stage5a.fuse(p,vote,active,ref['weight'])
    param = stage6.role_probability(b,counts,prior)
    sigmoid, w = stage7.sigmoid_fuse(param, vote, active, smax, gate)
    probabilities = dict(zip(MODELS,(base,mix(base),b,c,mix(b),mix(c),bc,mix(bc),sigmoid)))
    return probabilities, dict(vote=vote,active=active,smax=smax,gate_weight=w,counts=counts,param=param)


def reliability(p,y,k):
    confidence=p.max(1)
    good=p.argmax(1)==y
    bins=np.minimum((k*confidence).astype(int),k-1)
    result=[]
    for i in range(k):
        mask=bins==i
        result.append(dict(bin=i,lo=i/k,hi=(i+1)/k,rows=int(mask.sum()),
                           confidence=float(confidence[mask].mean()) if mask.any() else None,
                           accuracy=float(good[mask].mean()) if mask.any() else None))
    error=sum(r['rows']*abs(r['confidence']-r['accuracy']) for r in result if r['rows'])/len(y)
    return result,float(error)


def full_metrics(p,y,reverse,counts):
    prediction=p.argmax(1)
    same=prediction==reverse.argmax(1)
    rank=np.argsort(-p,axis=1,kind='stable')[:,:5]
    actual=p[np.arange(len(y)),y]
    top=counts.argmax(1)
    deviates=(counts.sum(1)>0)&(top!=y)
    err=deviates&(prediction!=y)
    wrong_shortcut=err&(prediction==top)
    base=stage6.metrics_direct(p,y)
    rel,ece=reliability(p,y,10)
    return dict(**base, macro_precision=float(precision_score(y,prediction,labels=EVENTS,average='macro',zero_division=0)),
                weighted_f1=float(f1_score(y,prediction,labels=EVENTS,average='weighted',zero_division=0)),
                top1=float((prediction==y).mean()),
                top3=float(np.any(rank[:,:3]==y[:,None],axis=1).mean()),
                top5=float(np.any(rank==y[:,None],axis=1).mean()),
                macro_roc_auc=float(roc_auc_score(y[:,None]==EVENTS,p,average='macro')),
                ece15=reliability(p,y,15)[1],ece10=ece,
                brier=float((np.square(p).sum(1)-2*actual+1).mean()),
                nll=float(-np.log(np.maximum(actual,np.finfo(float).tiny)).mean()),
                reverse_collision=float(same.mean()), non_top1_partner_acc=float((prediction[deviates]==y[deviates]).mean()),
                shortcut_error_rate=float(wrong_shortcut.sum()/err.sum()) if err.any() else None,
                shortcut_error_per_deviating_row=float(wrong_shortcut.sum()/deviates.sum()),
                deviating_rows=int(deviates.sum()),deviating_errors=int(err.sum()),
                shortcut_errors=int(wrong_shortcut.sum())),rel


def class_metrics(seed, y, base, final, classes):
    present=y[:,None]==EVENTS
    ba,fa=(average_precision_score(present,p,average=None) for p in (base,final))
    support,bf,_=distribution_metrics(y,base.argmax(1))
    _,ff,_=distribution_metrics(y,final.argmax(1))
    return [dict(seed=seed,event=int(c+1),group=next(k for k,flag in classes.items() if flag[c]),
                 test_support=int(support[c]),base_ap=ba[c],final_ap=fa[c],delta_ap=fa[c]-ba[c],
                 base_f1=bf[c],final_f1=ff[c],delta_f1=ff[c]-bf[c]) for c in EVENTS]


def correction_sets(test, scores):
    y=test.Y.to_numpy()
    wrong=scores['Baseline'].argmax(1)!=y
    results={k:set(test.index[wrong & (scores[k].argmax(1)==y)].tolist()) for k in ('A','B','C','Sigmoid')}
    return results


def correction_breakdown(sets):
    a,b,c,final=(sets[k] for k in ('A','B','C','Sigmoid'))
    sources={'only_A':a-b-c,'only_B':b-a-c,'only_C':c-a-b,
             'shared':(a&b)|(a&c)|(b&c),'new_final':final-(a|b|c)}
    return {k:dict(total=len(rows), retained_by_final=len(rows&final)) for k,rows in sources.items()}


def missing_groups(seed,test,ref,scores,targets):
    report=[]
    annotated=ref['frame'].drug.map(lambda d: bool(targets.get(d))).to_numpy()
    for g, mask in row_groups(ref['frame']).items():
        if g not in ('All','G1','G2','G3'):
            continue
        for tag, availability in [('annotated',annotated),('missing',~annotated)]:
            selected=mask & availability
            truth=test.Y.to_numpy()[selected]
            baseline=stage6.metrics_direct(scores['Baseline'][selected],truth) if len(truth) else {}
            for key, p in scores.items():
                if len(truth):
                    value=stage6.metrics_direct(p[selected],truth)
                    report.append(dict(seed=seed,slice=g,target=tag,model=key,rows=len(truth),
                        cold_drugs=int(ref['frame'].drug[selected].nunique()), classes=int(len(np.unique(truth))),
                        **value, **{f'delta_{m}':value[m]-baseline[m] for m in KEYS}))
    return report


def similarity_bins(seed, y, context, scores):
    s=context['smax']
    index=np.searchsorted(BINS[1:-1],s,side='right')
    results=[]
    for i in range(len(BINS)-1):
        sel=index==i
        baseline=stage6.observed_metrics(scores['Baseline'][sel],y[sel]) if sel.any() else {}
        for model in FLOW:
            metrics=stage6.observed_metrics(scores[model][sel],y[sel]) if sel.any() else dict(F1=None,AUPR=None)
            results.append(dict(seed=seed,bin=i,lo=BINS[i],hi=BINS[i+1],rows=int(sel.sum()),
                                rows_with_retrieval=int((sel&context['active']).sum()),
                                classes=len(np.unique(y[sel])),model=model,**metrics,
                                **{f'delta_{m}':metrics[m]-baseline[m] if sel.any() else None for m in ('F1','AUPR')}))
    return results


def sensitivity(seed,y,base,context,prior,gate):
    counts=context['counts']
    votes,active,smax=(context[k] for k in ('vote','active','smax'))
    supported=np.bincount(y,minlength=86)
    groups=[(c,np.flatnonzero(y==c)) for c in np.flatnonzero(supported)]
    output=[]
    for axis,settings in (
        ('alpha',((a,gate[2],gate[3]) for a in ALPHAS)),
        ('center',((prior[0],c,gate[3]) for c in CENTERS)),
        ('slope',((prior[0],gate[2],k) for k in SLOPES)),
        ('center_slope',((prior[0],c,k) for c in CENTERS for k in SLOPES)),
        ('locked',((prior[0],gate[2],gate[3]),)),
    ):
        for a,c,k in settings:
            param=context['param'] if a==prior[0] else stage6.role_probability(base,counts,(a,*prior[1:]))
            p,_=stage7.sigmoid_fuse(param,votes,active,smax,(*gate[:2],c,k))
            f1,ap=exact_macro(p,y,groups,supported)
            output.append(dict(seed=seed,sweep=axis,alpha=a,s0=c,k=k,F1=f1,AUPR=ap))
    return output


def histories():
    output,locks=[],{}
    for seed in SEEDS:
        for arm,name in [('baseline','Baseline'),('b12','B')]:
            path=b12.folder_for(arm,seed)/'history.jsonl'
            timeline=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            if [p['epoch'] for p in timeline]!=list(range(1,len(timeline)+1)):
                raise ValueError('Unexpected training history sequence')
            locks[f'{seed}/{name}']=dict(path=str(path),sha256=sha(path),epochs=len(timeline))
            for record in timeline:
                validation=record['validation'] or {}
                output.append(dict(seed=seed,model=name,epoch=record['epoch'],
                    train_loss=record['train_loss'],F1=validation.get('F1'),AUPR=validation.get('AUPR')))
    return output,locks


def ontology():
    origin=stage6.OUTPUT.parent/'race_c_v3_fast'/'ontology-map.json'
    result=read(origin)
    if sha(SA_DDI/'data/drugbank.tab')!=result['source_sha256']:
        raise ValueError('The source of the event descriptions changed')
    return {r['event']-1:r for r in result['events']},dict(path=str(origin),sha256=sha(origin))


@torch.inference_mode()
def virtual_features(model,indexed,cold_head,positions,anchor):
    sum_by_drug=np.zeros((int(positions.max())+1,128),dtype=np.float64)
    seen=0
    with ThreadPoolExecutor(max_workers=2) as executor:
        loader=indexed.loader(FAST_BUDGET['evaluation_batch_size'])
        for h,t,cross,y in prefetch(indexed,loader,executor):
            h,t,cross=(v.cuda(non_blocking=True) for v in (h,t,cross))
            H,T,_=model.readout(h,t,cross,joined=False) if anchor else model.encode(h,t,cross)
            stop=seen+len(y)
            flags=torch.as_tensor(cold_head[seen:stop],device='cuda')
            feature=torch.where(flags[:,None],H.mean(1),T.mean(1)).cpu().numpy()
            np.add.at(sum_by_drug,positions[seen:stop],feature)
            seen=stop
    if seen!=len(positions) or not np.isfinite(sum_by_drug).all():
        raise ValueError('Virtual feature inference missed or corrupted rows')
    return sum_by_drug/np.bincount(positions)[:,None]


def embeddings(state,outer,ref,targets,events,collate):
    stage6.setup_cuda()
    train,_,test=outer[0]
    frame=ref['frame']
    names,position=np.unique(frame.drug,return_inverse=True)
    counts=np.zeros((len(names),86),dtype=int)
    np.add.at(counts,(position,test.Y.to_numpy()),1)
    dominant=counts.argmax(1)
    labels=sorted(np.unique(dominant),key=lambda c:(-int((dominant==c).sum()),int(c)))[:6]
    main=np.isin(dominant,labels)
    annotated=np.array([bool(targets.get(d)) for d in names])
    cold_head=frame.cold_role.eq('head').to_numpy(copy=True)
    output={}
    points=[]
    for key,arm in [('Baseline','baseline'),('B','b12')]:
        folder=b12.folder_for(arm,42)
        asset=state.archived_assets(42,train) if arm=='b12' else None
        model=checkpoint_model(folder,42,asset)
        indexed=b12.AnchorRows(test,collate) if asset is not None else IndexedRows(test,collate)
        vectors=normalize(virtual_features(model,indexed,cold_head,position,asset is not None))
        # Each t-SNE sees the same drugs. Use the original normalized 128-D
        # geometry for separation statistics, with 2-D statistics shown separately.
        xy=TSNE(n_components=2,init='pca',perplexity=25,learning_rate='auto',random_state=42).fit_transform(vectors)
        dm=vectors@vectors.T
        np.fill_diagonal(dm,-np.inf)
        nearest=dm.argmax(1)
        ca,cm=normalize(np.stack((vectors[annotated].mean(0),vectors[~annotated].mean(0))))
        output[key]=dict(checkpoint_sha256=sha(folder/'best.pt'),
                         silhouette_128d=float(silhouette_score(vectors[main],dominant[main],metric='euclidean')),
                         davies_bouldin_128d=float(davies_bouldin_score(vectors[main],dominant[main])),
                         silhouette_2d=float(silhouette_score(xy[main],dominant[main])),
                         davies_bouldin_2d=float(davies_bouldin_score(xy[main],dominant[main])),
                         missing_centroid_cosine=float(ca@cm),
                         mixed_1nn=float((annotated!=annotated[nearest]).mean()),
                         mixed_1nn_annotated=float((~annotated[nearest[annotated]]).mean()),
                         mixed_1nn_missing=float(annotated[nearest[~annotated]].mean()))
        np.savez_compressed(OUTPUT/'tables'/f'virtual_{key}.npz',drug=names.astype(str),
                            features=vectors,tsne=xy,dominant_event=dominant+1,annotated=annotated)
        points.extend(dict(model=key,drug=d,x=float(z[0]),y=float(z[1]),dominant_event=int(c+1),
                           top_six=bool(selected),annotated=bool(present))
                      for d,z,c,selected,present in zip(names,xy,dominant,main,annotated))
        del model,asset
    return dict(drugs=len(names),annotated=int(annotated.sum()),missing=int((~annotated).sum()),
                random_mixing=float(2*annotated.sum()*(~annotated).sum()/(len(names)*(len(names)-1))),
                top_six=[dict(id=int(c+1),count=int((dominant==c).sum()),template=events[c]['template'],
                              mechanism=events[c]['mechanism']) for c in labels],per_model=output,
                tsne=dict(random_state=42,perplexity=25),
                features='pair-conditioned six-layer mean readout, per-drug mean across test rows, L2-normalized',
                label='predominant true event ID by cold-drug test row count; ties to smaller event ID',
                points=points)


def drug_names(ids):
    root=SA_DDI.parents[2]/'K-Paths-main/K-Paths-main/data/ddi86/downloads'
    # Use only DB IDs and names from a local metadata copy after selecting cases.
    found={}
    origins=[]
    for kind in ('train','test'):
        path=root/f'drugbank-{kind}.json'
        if not path.exists():
            continue
        origins.append(str(path))
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                item=json.loads(line)
                for i in ('1','2'):
                    d=item[f'drug{i}_db']
                    if d in ids and item.get(f'drug{i}_name'):
                        found.setdefault(d,item[f'drug{i}_name'])
                if ids<=found.keys():
                    return found,origins
    return found,origins


# Chinese translations, keyed by the original one-based DrugBank event ID.
EVENT_ZH = {
    4: '#Drug2 与 #Drug1 联用可使 #Drug2 的代谢增加。',
    8: '#Drug2 与 #Drug1 联用可使 #Drug2 的治疗效果增强。',
    9: '#Drug1 可能增强 #Drug2 的降血糖作用。',
    20: '#Drug1 可能增强 #Drug2 延长 QTc 的作用。',
    26: '#Drug1 可能减弱 #Drug2 的抗血小板作用。',
    33: '#Drug1 与 #Drug2 联用可增加 QTc 延长的风险或严重程度。',
    47: '#Drug2 与 #Drug1 联用可使 #Drug2 的代谢减慢。',
    49: '#Drug1 与 #Drug2 联用可增加不良反应的风险或严重程度。',
    56: '#Drug1 与 #Drug2 联用可增加低血压的风险或严重程度。',
    60: '#Drug1 可能增强 #Drug2 的降血压作用。',
    66: '#Drug1 与 #Drug2 联用可增加出血风险或严重程度。',
    73: '#Drug2 与 #Drug1 联用可使 #Drug2 的血清浓度升高。',
    75: '#Drug2 与 #Drug1 联用可使 #Drug2 的血清浓度降低。',
}


def cases(outer, ref, fps, scores, backwards, context, targets, events, prior, gate):
    train,_,test=outer[0]
    frame=ref['frame']
    y=test.Y.to_numpy()
    p={k:v.argmax(1) for k,v in scores.items()}
    observed=frame.drug.map(lambda d: bool(targets.get(d))).to_numpy()
    base_wrong=p['Baseline']!=y
    final_correct=p['Sigmoid']==y
    g1,g3=(frame.group.eq(key).to_numpy() for key in ('G1','G3'))
    smax,w,n=context['smax'],context['gate_weight'],context['counts']
    top=n.argmax(1)
    delta=scores['Sigmoid'][np.arange(len(y)),y]-scores['Baseline'][np.arange(len(y)),y]
    base_collision=p['Baseline']==backwards['Baseline'].argmax(1)
    final_collision=p['Sigmoid']==backwards['Sigmoid'].argmax(1)
    naive_path=stage7.OUTPUT/'b12-ablations'/'b12_naive'/'seed-42'/'test-scores.npz'
    naive=archive_scores(naive_path,test,read(naive_path.parent/'metrics.json')['scores_sha256'])
    low_gate=gate[0]+(gate[1]-gate[0])*expit(gate[3]*(.35-gate[2]))
    high_gate=gate[0]+(gate[1]-gate[0])*expit(gate[3]*(.60-gate[2]))
    screens=[
        ('高相似检索纠错',g1 & (smax>=.60) & (w>=high_gate) & (p['A']==y),
         [smax, (p['B']!=y)&(p['C']!=y), delta]),
        ('低相似有靶点纠错',g3 & observed & frame.chemical_similarity.lt(.35).to_numpy() &
         (w<=low_gate) & (p['A']!=y) & (p['B']==y), [context['active'],p['C']!=y,delta]),
        ('无靶点的跨模态与角色协同',g3 & ~observed & (naive.argmax(1)!=y) & (p['BC']==y),
         [(p['B']!=y)&(p['C']!=y),p['A']!=y,delta]),
        ('有向角色与搭档捷径修复', (n.sum(1)>0) & (top!=y) & ((p['Baseline']==top)|base_collision)
         & (p['C']==y), [(p['Baseline']==top)&base_collision&~final_collision,
                         (p['Baseline']==top)&~final_collision,delta]),
    ]
    picked=[]
    used=set()
    for i,(label,mask,priority) in enumerate(screens,1):
        valid=np.flatnonzero(base_wrong & final_correct & mask)
        if not len(valid):
            raise ValueError(f'No real test row meets the screen for case {i}')
        order=sorted(valid,key=lambda j:(frame.drug.iloc[j] not in used,*(v[j] for v in priority),
                                          -int(test.index[j])),reverse=True)
        j=order[0]
        used.add(frame.drug.iloc[j])
        picked.append((i,label,j,len(valid)))
    ids={d for _,_,j,_ in picked for d in (test.ID1.iloc[j],test.ID2.iloc[j])}
    drug_labels,metadata_paths=drug_names(ids)
    with GRAPH_CACHE.open('rb') as handle:
        structures=pickle.load(handle)
    result=[]
    for i,label,j,n_valid in picked:
        u,v=test.ID1.iloc[j],test.ID2.iloc[j]
        cold,partner,role=(frame[k].iloc[j] for k in ('drug','partner','cold_role'))
        true,wrong=int(y[j]),int(p['Baseline'][j])
        template=events[true]['template']
        translation=EVENT_ZH.get(true+1)
        candidates=(train.loc[train.ID2.eq(partner)] if role=='head' else train.loc[train.ID1.eq(partner)])
        field='ID1' if role=='head' else 'ID2'
        neighbors=[]
        for drug,pairs in candidates.groupby(field):
            sim=float(DataStructs.TanimotoSimilarity(fps[cold],fps[drug]))
            if sim>0:
                neighbors.append(dict(drug=str(drug), similarity=sim,
                    events={int(c+1):int(number) for c,number in pairs.Y.value_counts().items()}))
        neighbors.sort(key=lambda r:(-r['similarity'],r['drug']))
        if neighbors:
            np.testing.assert_allclose(neighbors[0]['similarity'],smax[j],atol=1e-14,rtol=0)
        else:
            assert smax[j]==0
        trajectories={k:dict(top1=int(arr[j].argmax()+1), true=float(arr[j,true]), wrong=float(arr[j,wrong]))
                      for k,arr in {**scores,'Naive':naive}.items()}
        result.append(dict(case=i,theme=label,screen_matches=n_valid,row=int(test.index[j]),
                           drug_u_id=u,drug_v_id=v,drug_u_name=drug_labels.get(u),drug_v_name=drug_labels.get(v),
                           drug_u_smiles=structures[u][0],drug_v_smiles=structures[v][0],
                           cold_drug=cold,partner=partner,cold_role=role,group=frame.group.iloc[j],
                           true_event=true+1,true_event_en=template,true_event_zh=translation,
                           wrong_event=wrong+1,wrong_event_en=events[wrong]['template'],
                           smax=float(smax[j]),global_similarity=float(frame.chemical_similarity.iloc[j]),
                           retrieval_active=bool(context['active'][j]),weight=float(w[j]),
                           target_annotated=bool(observed[j]),cold_targets=sorted(targets.get(cold,[])),
                           partner_targets=sorted(targets.get(partner,[])),nearest_directional_train=neighbors[:5],
                           partner_top_event=int(top[j]+1) if n[j].sum() else None,
                           partner_true_count=int(n[j,true]),partner_wrong_count=int(n[j,wrong]),
                           prior_alpha=float(prior[0]),prior_epsilon=float(prior[1]),prior_beta=float(prior[2]),
                           baseline_collision=bool(base_collision[j]),ours_collision=bool(final_collision[j]),
                           reverse_top1={k:int(arr[j].argmax()+1) for k,arr in backwards.items()},
                           probabilities=trajectories))
        say(f'Case {i} {u} -> {v}, event {true+1}, {template}, matches {n_valid}')
    return dict(seed=42,drug_name_sources=metadata_paths,notes='Outcome-selected examples for diagnosis; no fitting or calibration',
                cases=result)


def summarize_sensitivity(rows):
    result={}
    for kind,columns in [('alpha',('alpha',)),('center',('s0',)),('slope',('k',)),
                         ('center_slope',('s0','k'))]:
        subset=[r for r in rows if r['sweep']==kind]
        result[kind]=group_stats(subset,columns,('F1','AUPR'))
    result['locked']=[r for r in rows if r['sweep']=='locked']
    return result


def add_curve_data(report):
    grid=np.linspace(0.,1.,201)
    all_weights=[]
    for seed in SEEDS:
        a,b,c,k=report['similarity']['gates'][str(seed)]['weight_parameters']
        all_weights.append(a+(b-a)*expit(k*(grid-c)))
    weight=np.stack(all_weights)
    report['similarity']['mean_gate_curve']=[
        dict(smax=float(x),mean=float(value.mean()),std=float(value.std(ddof=1)),
             **{f'seed_{seed}':float(w) for seed,w in zip(SEEDS,value)})
        for x,value in zip(grid,weight.T)]
    csv_table('sigmoid_gate_curve',report['similarity']['mean_gate_curve'])
    near=[]
    for seed in SEEDS:
        rows=[r for r in report['sensitivity']['per_seed'] if r['seed']==seed]
        lock=next(r for r in rows if r['sweep']=='locked')
        local=[r for r in rows if r['sweep']=='center_slope' and abs(r['s0']-lock['s0'])<=.10+1e-12
               and abs(r['k']-lock['k'])<=4]
        near.append(dict(seed=seed,cells=len(local),
            ranges={m:[min((r[m]-lock[m] for r in local),default=None),max((r[m]-lock[m] for r in local),default=None)]
                    for m in ('F1','AUPR')}))
    report['sensitivity']['near_lock']=near
    for r in report['sensitivity']['aggregate']['locked']:
        expected=next(q for q in report['extended']['per_seed'] if q['seed']==r['seed'] and q['model']=='Sigmoid')
        np.testing.assert_allclose([r[k] for k in ('F1','AUPR')],[expected[k] for k in ('F1','AUPR')],atol=1e-12,rtol=0)


def analyze():
    rows,collate,split,_=data()
    state=LockedOuterInputs(rows,collate)
    fps,sizes=state.fps,state.sizes
    targets,target_source=stage6.raw_targets()
    events,event_source=ontology()
    archived6=read(stage6.OUTPUT/'summary.json')
    archived7=read(stage7.OUTPUT/'summary.json')
    ext,pc,sim,missing,sens,rel=[],[],[],[],[],[]
    slice_by_seed={}
    pooled={k:set() for k in ('A','B','C','Sigmoid')}
    correction_by_seed={}
    gates={}
    verification=[]
    for seed in SEEDS:
        outer=locked_split(rows,split,seed)
        train,_,test=outer[0]
        y=test.Y.to_numpy()
        ref=stage5d.references(seed,outer,fps,sizes)
        prior,gate,proof=calibrations(seed,outer,archived7)
        gates[str(seed)]=dict(prior=prior,weight_parameters=gate,
                              order=['w_min','w_max','s0','k'])
        recomputed,ctx=build_probs(seed,outer,ref,fps,prior,gate)
        backwards,_=build_probs(seed,outer,ref,fps,prior,gate,reverse=True)
        scores={}
        for key in MODELS:
            if key=='Sigmoid':
                path=Path(proof['path'])
                checksum=proof['sha256']
                expected=archived7['per_seed'][str(seed)]['sigmoid']['arm']
                with np.load(path,allow_pickle=False) as saved:
                    for name in ('smax','gate_weight','active'):
                        field={'smax':'same_partner_smax','active':'usable_retrieval'}.get(name,name)
                        np.testing.assert_array_equal(saved[field],ctx[name])
            else:
                path=stage6.OUTPUT/'scores'/key/f'seed-{seed}'/'test-scores.npz'
                checksum=archived6['per_seed'][str(seed)]['scores'][key]['sha256']
                expected=archived6['per_seed'][str(seed)]['models'][key]
            p=archive_scores(path,test,checksum)
            np.testing.assert_allclose(recomputed[key],p,atol=1e-14,rtol=0)
            scores[key]=p
            extended,bins=full_metrics(p,y,backwards[key],ctx['counts'])
            ext.append(dict(seed=seed,model=key,rows=len(y),**extended))
            rel.extend(dict(seed=seed,model=key,**item) for item in bins)
            error=max(abs(extended[m]-expected['All'][m]) for m in KEYS)
            if error>=1e-6:
                raise ValueError(f'Archived Macro-F1/AP/Recall disagree for {key} seed {seed}')
            verification.append(dict(seed=seed,model=key,path=str(path),sha256=checksum,max_metric_error=error))
        current={k:slice_score(p,y,ref['frame'],ref['classes']) for k,p in scores.items()}
        slice_by_seed[str(seed)]=current
        pc.extend(class_metrics(seed,y,scores['Baseline'],scores['Sigmoid'],ref['classes']))
        sim.extend(similarity_bins(seed,y,ctx,scores))
        sens.extend(sensitivity(seed,y,scores['B'],ctx,prior,gate))
        missing_scores={k:scores[k] for k in ('Baseline','B','Sigmoid')}
        if seed==42:
            for k,arm in [('Naive','b12_naive'),('NoDrop','b12_nodrop')]:
                origin=stage7.OUTPUT/'b12-ablations'/arm/'seed-42'
                missing_scores[k]=archive_scores(origin/'test-scores.npz',test,read(origin/'metrics.json')['scores_sha256'])
        missing.extend(missing_groups(seed,test,ref,missing_scores,targets))
        fixed=correction_sets(test,scores)
        for key,s in fixed.items():
            pooled[key].update((seed,row) for row in s)
        correction_by_seed[str(seed)]=dict(matrix=stage6.overlap(fixed),counts={k:len(v) for k,v in fixed.items()},
            breakdown=correction_breakdown(fixed),corrected_rows={k:sorted(v) for k,v in fixed.items()})
        say(f'Seed {seed} paired metrics verified, {len(y)} rows')
        if seed==42:
            case_report=cases(outer,ref,fps,scores,backwards,ctx,targets,events,prior,gate)
            save_json(OUTPUT/'cases'/'case_studies.json',case_report)
            embedding=embeddings(state,outer,ref,targets,events,collate)
    timeline,histories_lock=histories()
    main_keys=tuple(k for k in ext[0] if k not in ('model','seed','rows','deviating_rows','deviating_errors','shortcut_errors'))
    extended_table=group_stats(ext,('model',),main_keys)
    for item in extended_table:
        values=[r for r in ext if r['model']==item['model']]
        base=[r for r in ext if r['model']=='Baseline']
        item['paired_delta']={k:stats([a[k]-b[k] for a,b in zip(values,base) if a[k] is not None and b[k] is not None])
                              for k in main_keys}
    class_table=group_stats(pc,('event',),('delta_ap','delta_f1','test_support'))
    for row in class_table:
        event=row['event']
        groups=[r['group'] for r in pc if r['event']==event]
        row['group_by_seed']=dict(zip(map(str,SEEDS),groups))
        row['group']=max(('Head','Middle','Tail'),key=groups.count)
        row['event_en']=events[event-1]['template']
    class_counts={}
    for g in ('All','Head','Middle','Tail'):
        selected=[item for item in class_table if g=='All' or item['group']==g]
        class_counts[g]=dict(events=len(selected))
        for m in ('delta_ap','delta_f1'):
            gains=np.array([r['metrics'][m]['mean'] for r in selected])
            class_counts[g].update({f'{m}_positive':int((gains>0).sum()),f'{m}_gt_10pp':int((gains>.10).sum())})
    slice_aggregate={}
    for name in MODELS:
        pairs=[stage5d.paired(v[name],v['Baseline']) for v in slice_by_seed.values()]
        slice_aggregate[name]=stage5d.summarize(pairs)
    missing_metrics=group_stats(missing,('slice','target','model'),(*KEYS,'rows','cold_drugs',*(f'delta_{m}' for m in KEYS)))
    training_metrics=group_stats(timeline,('model','epoch'),('train_loss','F1','AUPR'))
    calibration=group_stats(rel,('model','bin'),('confidence','accuracy','rows'))
    report=dict(
        seeds=list(SEEDS), source_checks=dict(forward=verification,stage6_summary_sha256=sha(stage6.OUTPUT/'summary.json'),
          stage7_summary_sha256=sha(stage7.OUTPUT/'summary.json'),reverse_scores={
              str(s):sha(STAGE5B/'outer-inputs'/f'seed-{s}'/'reverse-logits.npz') for s in SEEDS},
          history=histories_lock,targets=target_source,events=event_source),
        definitions=dict(top_k='Stable descending ranking, class index breaks exact ties',
          ece='Top-label confidence, equal-width bins. Primary ECE is 15-bin; diagram also reports ECE10.',
          brier='Multiclass sum over 86 classes per row, averaged over rows',
          reverse='Same class on original direction and swapped inputs; archived FP32 reverse logits, recomputing both role counts and directed votes after swap',
          shortcut='Among wrong predictions on rows whose true event differs from an observed same-role partner Top-1',
          sensitivity='Outer test descriptive grid only; parameters and main outcomes remain the original inner-cold lock',
          class_frequency='Seed-specific train-frequency class group; aggregate class uses majority group (Head, Middle, Tail order on ties)',
          missing='No typed target annotation in the frozen Bio2RDF snapshot',
          uncertainties='Sample standard deviations across observed seeds; no interpolation of skipped validation epochs',
          case_selection='Conditioned on correction; descriptive mechanisms and examples, no causal inference'),
        extended=dict(per_seed=ext,aggregate=extended_table),
        slices=dict(per_seed=slice_by_seed,aggregate=slice_aggregate),
        per_class=dict(per_seed=pc,aggregate=class_table,counts=class_counts),
        similarity=dict(per_seed=sim,aggregate=group_stats(sim,('model','bin'),
                        ('F1','AUPR','rows','rows_with_retrieval','classes','delta_F1','delta_AUPR')),
                        bins=BINS.tolist(),gates=gates),
        training=dict(per_seed=timeline,aggregate=training_metrics),
        sensitivity=dict(per_seed=sens,aggregate=summarize_sensitivity(sens)),
        reliability=dict(per_seed=rel,aggregate=calibration),
        missing=dict(per_seed=missing,aggregate=missing_metrics),
        correction=dict(per_seed=correction_by_seed,pooled_jaccard=stage6.overlap(pooled),pooled_breakdown=correction_breakdown(pooled)),
        embeddings=embedding, cases=case_report,
        historical=archived6['comparison'])
    csv_table('extended_metrics',ext)
    csv_table('extended_metrics_aggregate',[dict(model=r['model'],metric=m,**v,
                                                delta_mean=r['paired_delta'][m]['mean'],
                                                delta_std=r['paired_delta'][m]['std'])
                                          for r in extended_table for m,v in r['metrics'].items()])
    csv_table('per_class_gains',[dict(event=r['event'],group=r['group'],event_en=r['event_en'],
                  **{f'{k}_{stat}':r['metrics'][k][stat] for k in ('delta_ap','delta_f1','test_support')
                     for stat in ('mean','std')}) for r in class_table])
    csv_table('per_class_gains_by_seed',pc)
    for key,values in [('similarity_bins',sim),('sensitivity',sens),('training_dynamics',timeline),
                       ('reliability',rel),('missing_target_sigmoid',missing),('representation_tsne',embedding['points'])]:
        csv_table(key,values)
    csv_table('case_studies',[dict(case=c['case'],row=c['row'],drug_u_id=c['drug_u_id'],drug_v_id=c['drug_v_id'],
        drug_u_name=c['drug_u_name'],drug_v_name=c['drug_v_name'],cold_role=c['cold_role'],
        true_event=c['true_event'],true_event_en=c['true_event_en'],true_event_zh=c['true_event_zh'],
        base_wrong_event=c['wrong_event'],smax=c['smax'],weight=c['weight'],target_annotated=c['target_annotated'],
        model=k,**item) for c in case_report['cases'] for k,item in c['probabilities'].items()])
    save_json(OUTPUT/'summary.json',report)
    say('Analysis computed and verified')
    return report


COLORS = ['#1B4F66','#2A9D8F','#E76F51','#E9C46A','#457B9D','#7F8C8D']
INK,TEAL,ORANGE,GOLD,BLUE,GRAY=COLORS
LABEL = {'Baseline':'Baseline','A':'+A (化学检索)','B':'+B (跨模态对齐)','C':'+C (角色先验)',
         'AB':'+A+B','AC':'+A+C','BC':'+B+C','ABC-fixed':'初步 Ours','Sigmoid':'Unified Ours',
         'Naive':'朴素靶点融合','NoDrop':'去模态丢弃与对齐'}
PALETTE = dict(zip(('Baseline','A','B','C','BC','Sigmoid','ABC-fixed','Naive','NoDrop'),
                  (GRAY,BLUE,TEAL,GOLD,ORANGE,INK,GOLD,BLUE,ORANGE)))
MARKERS = ('o','s','^','D','P','v')
FIGURES = ('overall_and_ablation','slice_performance','similarity_gate_process',
           'training_and_missing_target','sensitivity_calibration_perclass','representation_tsne',
           'orthogonality_and_pathology','case_studies')
MECHANISM_ZH = {'metabolism':'代谢','serum_concentration':'血清浓度','vascular_blood_pressure':'血压与血管',
                'cardiac_rhythm':'心律','general_adverse_effects':'不良反应','coagulation_platelets':'凝血',
                'bioavailability':'生物利用度','absorption':'吸收','cns_activity':'中枢神经活动',
                'therapeutic_response':'疗效','fluid_electrolytes':'体液与电解质'}
EVENT_SHORT = {6:'抗凝作用增强',47:'代谢降低',49:'不良反应风险增加',70:'疗效降低',
               73:'血清浓度升高',75:'血清浓度降低'}


def metric_lookup(rows, *keys):
    return {tuple(r[k] for k in keys):r['metrics'] for r in rows}


def style(ax, axis='y'):
    for side in ('top','right'):
        ax.spines[side].set_visible(False)
    ax.spines[['left','bottom']].set_color('#B7C2C7')
    ax.grid(axis=axis,ls='--',lw=.65,color='#D8E0E4',alpha=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=3,color='#A2AEB3')


def panel(ax,label):
    ax.set_title(label,loc='left',fontweight='bold',pad=13,color=INK)


def fig_legend(fig, handles, columns, y=.035):
    fig.legend(*handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=columns,frameon=False,
               fontsize=10,columnspacing=1.35, handletextpad=.5)


def bar_group(ax, groups, models, cell, metric, annotate=False):
    x=np.arange(len(groups))
    width=.81/len(models)
    for i,m in enumerate(models):
        summaries=[cell(m,g)[metric] for g in groups]
        means=np.array([v['mean'] for v in summaries])*100
        errs=np.array([v['std'] or 0. for v in summaries])*100
        bars=ax.bar(x+(i-(len(models)-1)/2)*width,means,width*.90,color=PALETTE[m],
                    yerr=errs,capsize=2,error_kw={'elinewidth':.8,'alpha':.72},label=LABEL[m])
        if annotate and m=='Sigmoid':
            for bar,mean,err in zip(bars,means,errs):
                ax.text(bar.get_x()+bar.get_width()/2,mean+err+1.3,f'{mean:.1f}',ha='center',
                        va='bottom',fontsize=8,color=INK)
    style(ax)


def curve(ax,x,rows,color,label,marker=None,linestyle='-'):
    mean=np.asarray([p['mean'] if p['mean'] is not None else np.nan for p in rows])*100
    std=np.asarray([p['std'] if p['std'] is not None else 0. for p in rows])*100
    ax.plot(x,mean,color=color,label=label,linewidth=2,marker=marker,markersize=4,linestyle=linestyle)
    ax.fill_between(x,mean-std,mean+std,color=color,alpha=.105,linewidth=0)


def fig1(plt,r):
    fig,(left,right)=plt.subplots(1,2,figsize=(14.2,5.8),gridspec_kw={'width_ratios':[1.1,1.]})
    fig.subplots_adjust(left=.08,right=.985,bottom=.22,top=.865,wspace=.26)
    agg=metric_lookup(r['extended']['aggregate'],'model')
    historical=r['historical']
    fp=historical['hdn_50_epoch']['mean_sd']
    cross=[(e['name'],e['F1'],e['AUPR']) for e in historical['historical']]
    cross.extend([('HDN 50轮',fp['F1']['mean'],fp['AUPR']['mean']),
                  ('Baseline',agg['Baseline',]['F1']['mean'],agg['Baseline',]['AUPR']['mean']),
                  ('Unified Ours',agg['Sigmoid',]['F1']['mean'],agg['Sigmoid',]['AUPR']['mean'])])
    x=np.arange(len(cross))
    for k,color,label in [(1,BLUE,'Macro-F1'),(2,TEAL,'Macro-AP')]:
        delta=-.18 if k==1 else .18
        for j,e in enumerate(cross):
            if e[k] is None:
                left.text(x[j]+delta,4,'—',ha='center',fontsize=9,color=GRAY)
                continue
            left.bar(x[j]+delta,e[k]*100,width=.33,color=INK if j==len(cross)-1 and k==1 else color,
                     alpha=1. if j==len(cross)-1 else .82,label=label if j==len(cross)-1 else None)
            left.text(x[j]+delta,e[k]*100+1.2,f'{e[k]*100:.1f}',ha='center',fontsize=8.3)
    left.set_xticks(x,[e[0] for e in cross],rotation=24,ha='right')
    left.set_ylim(0,104)
    left.set_ylabel('指标（%）')
    panel(left,'(a) DrugBank 86 类横向对照')
    style(left)
    left.text(.01,-.23,'— 表示历史归档缺少 AP；历史模型的种子数见报告。',transform=left.transAxes,
              fontsize=9,color=GRAY)
    chain=('Baseline','A','BC','ABC-fixed','Sigmoid')
    for m,color,dx in [('F1',BLUE,-.18),('AUPR',TEAL,.18)]:
        p=[agg[k,][m] for k in chain]
        means=np.array([z['mean'] for z in p])*100
        err=np.array([z['std'] for z in p])*100
        right.bar(np.arange(len(chain))+dx,means,yerr=err,width=.33,color=color,capsize=3,
                  error_kw={'elinewidth':.9})
        for i,(mean,std) in enumerate(zip(means,err)):
            step=f'\n{mean-means[i-1]:+.2f}' if i else ''
            right.text(i+dx,mean+std+1.2,f'{mean:.2f}{step}',ha='center',va='bottom',fontsize=7.7)
    right.set_xticks(range(len(chain)),['Baseline','+A','+B+C','初步 Ours','Unified Ours'])
    right.set_ylim(0,105)
    panel(right,'(b) 代表配置的递进消融')
    right.set_ylabel('3 种子均值（%）')
    right.text(.02,-.16,'柱顶第二行是相对前一配置的变化（pp）。误差棒为 ±1 SD。',
               transform=right.transAxes,fontsize=9,color=GRAY)
    style(right)
    fig_legend(fig,left.get_legend_handles_labels(),2,.03)
    return fig


def fig2(plt,r):
    fig,axes=plt.subplots(2,3,figsize=(15.5,8.3),sharey=True)
    fig.subplots_adjust(left=.06,right=.984,bottom=.15,top=.91,wspace=.19,hspace=.39)
    data=r['slices']['aggregate']
    groups=(('Head','Middle','Tail'),('G1','G2','G3'),('Head-cold','Tail-cold'))
    models=('Baseline','A','B','BC','Sigmoid')
    for i,m in enumerate(('AUPR','F1')):
        for j,g in enumerate(groups):
            ax=axes[i,j]
            bar_group(ax,g,models,lambda key,s:data[key][s]['arm'],m,True)
            ax.set_xticks(range(len(g)),g)
            ax.set_ylim(0,112)
            panel(ax,f'({chr(97+i*3+j)}) '+('长尾频次','结构相似度','冷药角色')[j])
            if j==0:
                ax.set_ylabel(('Macro-AP' if i==0 else 'Macro-F1')+'（%）')
            if i==0 and j<2:
                val=data['Sigmoid'][g[-1]]['delta'][m]['mean']*100
                ax.text(.98,.97,f'{g[-1]}  {val:+.2f} pp',transform=ax.transAxes,ha='right',
                        va='top',fontweight='bold',color=INK,
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=2))
    fig_legend(fig,axes[0,0].get_legend_handles_labels(),5,.035)
    return fig


def fig3(plt,r):
    fig,axes=plt.subplots(1,2,figsize=(14.3,5.9))
    fig.subplots_adjust(left=.065,right=.94,bottom=.265,top=.89,wspace=.32)
    matrix=metric_lookup(r['similarity']['aggregate'],'model','bin')
    x=(BINS[1:]+BINS[:-1])/2
    samples=np.array([matrix['Baseline',i]['rows']['mean'] for i in range(len(x))])
    gate_points=r['similarity']['mean_gate_curve']
    grid,weight,weight_sd=(np.array([p[k] for p in gate_points]) for k in ('smax','mean','std'))
    for j,ax in enumerate(axes):
        metric=('AUPR','F1')[j]
        twin=ax.twinx()
        twin.bar(x,.26*samples/samples.max(),width=np.diff(BINS)*.9,color='#B8C7CE',alpha=.29,
                 label='样本分布（相对最大桶）',zorder=0)
        twin.plot(grid,weight,color=ORANGE,linestyle='--',label='Sigmoid 平均权重',lw=2.2)
        twin.fill_between(grid,weight-weight_sd,weight+weight_sd,
                          color=ORANGE,alpha=.08,linewidth=0)
        twin.set_ylim(0,1.04)
        twin.set_ylabel('检索权重',color=ORANGE)
        twin.spines[['top','right','left']].set_visible(False)
        twin.tick_params(axis='y',colors=ORANGE)
        ax.set_zorder(twin.get_zorder()+1)
        ax.patch.set_visible(False)
        for i,name in enumerate(FLOW):
            graph=[matrix[name,bin][metric] for bin in range(len(x))]
            color=PALETTE[name] if name!='BC' else BLUE
            curve(ax,x,graph,color,LABEL[name],MARKERS[i])
        ax.set_xticks(x,[f'{a:.2f}–{b:.2f}' for a,b in zip(BINS,BINS[1:])],fontsize=8)
        ax.set_xlim(0,1)
        ax.set_ylim(0,106)
        ax.set_ylabel(('Macro-AP' if j==0 else 'Macro-F1')+'（%）')
        ax.set_xlabel('同搭档同方向最大相似度 $s_{max}$')
        panel(ax,f'({chr(97+j)}) '+('平均精度随相似度的变化','F1 随相似度的变化')[j])
        style(ax)
        if j==0:
            h,l=ax.get_legend_handles_labels()
            ht,lt=twin.get_legend_handles_labels()
            fig_legend(fig,(h+ht,l+lt),4,.02)
    fig.text(.5,.142,'阴影为跨种子 ±1 SD；无邻居行归入第一桶且实际权重为零。',ha='center',fontsize=9,color=GRAY)
    return fig


def fig4(plt,r):
    fig,(a,b)=plt.subplots(1,2,figsize=(14.2,5.5),gridspec_kw={'width_ratios':[1.,1.13]})
    fig.subplots_adjust(left=.075,right=.988,bottom=.23,top=.88,wspace=.22)
    h=metric_lookup(r['training']['aggregate'],'model','epoch')
    for name in ('Baseline','B'):
        for metric,ls,mark in [('F1','--','o'),('AUPR','-','s')]:
            selection=[i for i in range(1,31) if (name,i) in h and h[name,i][metric]['n']]
            curve(a,selection,[h[name,i][metric] for i in selection],PALETTE[name],
                  LABEL[name]+(' F1' if metric=='F1' else ' AP'),mark,ls)
    a.set(xlim=(1,30.4),xlabel='Epoch',ylabel='Warm-val 指标（%）')
    panel(a,'(a) 验证集收敛动态')
    style(a)
    a.legend(loc='lower right',frameon=False,fontsize=9)
    fig.text(.078,.105,'曲线连接实际验证轮次；阴影为可用种子的 ±1 SD。',fontsize=9,color=GRAY)
    source={(q['model'],q['slice'],q['target']):q for q in r['missing']['per_seed'] if q['seed']==42}
    groups=[('All','annotated'),('All','missing'),('G3','missing')]
    bar_group(b,groups,MISSING,lambda name,g:{'F1':{'mean':source[(name,*g)]['F1'],'std':0}},'F1',True)
    b.set_xticks(range(3),['有靶点冷药','无靶点冷药','G3 无靶点冷药'])
    b.set(ylabel='Macro-F1（%）',ylim=(0,105))
    panel(b,'(b) 靶点缺失鲁棒性 · Seed 42')
    fig_legend(fig,b.get_legend_handles_labels(),5,.025)
    return fig


def fig5(plt,r):
    fig=plt.figure(figsize=(15.2,5.7))
    grid=fig.add_gridspec(2,3,left=.062,right=.984,bottom=.19,top=.88,wspace=.26,hspace=.52,
                          width_ratios=[1.,1.,1.15])
    upper=fig.add_subplot(grid[0,0])
    lower=fig.add_subplot(grid[1,0])
    reliability_ax=fig.add_subplot(grid[:,1])
    class_ax=fig.add_subplot(grid[:,2])
    variants=r['sensitivity']['aggregate']
    for ax,key,variable,color,subtitle in [(upper,'alpha','alpha',INK,'(a) 强度与拐点敏感性'),
                                          (lower,'center','s0',TEAL,None)]:
        vv=variants[key]
        x=[it[variable] for it in vv]
        curve(ax,x,[it['metrics']['AUPR'] for it in vv],color,'Macro-AP','o')
        locked=sorted({e[variable] for e in variants['locked']})
        for value in locked:
            ax.axvline(value,color=ORANGE,linestyle=':',lw=1.2)
        ax.set(xlabel='角色先验强度 α' if key=='alpha' else r'Sigmoid 拐点 $s_0$',
               ylabel='Macro-AP（%）')
        if subtitle:
            panel(ax,subtitle)
        style(ax)
    fig.text(.062,.075,'橙色竖线为内层锁定值。外层扫描只作敏感性诊断。',fontsize=9,color=GRAY)
    score=metric_lookup(r['extended']['aggregate'],'model')
    by_model=metric_lookup(r['reliability']['aggregate'],'model','bin')
    for model,marker in zip(REAL,MARKERS):
        values=[by_model[model,j] for j in range(10) if by_model[model,j]['confidence']['n']]
        v=[g['confidence']['mean'] for g in values]
        actual=[g['accuracy']['mean'] for g in values]
        reliability_ax.plot(np.array(v)*100,np.array(actual)*100,marker=marker,ms=4,lw=1.8,
                     color=PALETTE[model],label=f"{LABEL[model]}  {score[model,]['ece10']['mean']*100:.2f}%")
    reliability_ax.plot([0,100],[0,100],ls='--',color='#96A0A5',lw=1)
    reliability_ax.set(xlim=(0,100),ylim=(0,100),xlabel='平均最大置信度（%）',ylabel='实际正确率（%）')
    panel(reliability_ax,'(b) 置信度可靠性 · ECE10')
    reliability_ax.legend(loc='upper left',fontsize=8.2,frameon=False)
    style(reliability_ax,'both')
    gains=sorted(r['per_class']['aggregate'],key=lambda q:q['metrics']['delta_ap']['mean'])
    values=np.array([c['metrics']['delta_ap']['mean'] for c in gains])*100
    class_ax.bar(np.arange(len(gains))+1,values,width=.88,color=np.where(values>0,TEAL,ORANGE))
    class_ax.axhline(0,color=GRAY,lw=.75)
    class_ax.set(xlim=(0,87),xlabel='事件类别（按收益从低到高）',ylabel='相对 Baseline 的 ΔAP（pp）')
    class_ax.set_xticks([1,20,40,60,86])
    panel(class_ax,'(c) 86 类逐类 AP 收益')
    style(class_ax)
    n=r['per_class']['counts']['All']['delta_ap_positive']
    class_ax.text(.055,.97,f'{n}/86 类 AP 提升',transform=class_ax.transAxes,va='top',
                  fontweight='bold',color=INK,bbox=dict(facecolor='white',edgecolor='none',pad=2))
    return fig


def fig6(plt,r):
    fig,axes=plt.subplots(1,3,figsize=(14.5,5.25))
    fig.subplots_adjust(left=.055,right=.985,bottom=.23,top=.84,wspace=.19)
    df=pd.DataFrame(r['embeddings']['points'])
    metadata=r['embeddings']['per_model']
    categories=r['embeddings']['top_six']
    for i,key in enumerate(('Baseline','B')):
        ax=axes[i]
        p=df[df.model==key]
        for j,e in enumerate(categories):
            selected=p[p.dominant_event==e['id']]
            label=f"E{e['id']} {EVENT_SHORT.get(e['id'],MECHANISM_ZH.get(e['mechanism'], ''))}".strip()
            ax.scatter(selected.x,selected.y,s=30,color=COLORS[j],marker=MARKERS[j],
                       alpha=.8,linewidths=.3,edgecolors='white',label=label)
        panel(ax,f'({chr(97+i)}) '+LABEL[key])
        ax.text(.015,.99,f"128 维 Silhouette  {metadata[key]['silhouette_128d']:.3f}",
                transform=ax.transAxes,va='top',color=INK,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1.5))
    b=df[df.model=='B']
    for present,color,marker,label in [(True,TEAL,'o','有靶点'),(False,ORANGE,'^','无靶点')]:
        sel=b[b.annotated==present]
        axes[2].scatter(sel.x,sel.y,s=28,color=color,marker=marker,alpha=.72,edgecolors='white',
                        linewidths=.25,label=f'{label}（{len(sel)}）')
    panel(axes[2],'(c) 模块 B 表征与靶点缺失')
    axes[2].text(.015,.99,f"跨组 1-NN  {metadata['B']['mixed_1nn']*100:.1f}%",
                 transform=axes[2].transAxes,va='top',color=INK,
                 bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1.5))
    axes[2].legend(loc='lower right',fontsize=9,frameon=False)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('t-SNE')
        ax.spines[['left','top','right']].set_visible(False)
        ax.spines['bottom'].set_color('#BBC5CB')
        ax.margins(.12)
    fig_legend(fig,axes[0].get_legend_handles_labels(),6,.043)
    fig.text(.5,.132,'前两图展示主事件最多的六类，第三图展示全部冷药。每点为一个冷药。',ha='center',
             fontsize=9,color=GRAY)
    return fig


def fig7(plt,r):
    fig=plt.figure(figsize=(15.3,6.1))
    layout=fig.add_gridspec(1,2,left=.075,right=.98,bottom=.22,top=.88,wspace=.29,width_ratios=[1.12,1])
    side=layout[0,0].subgridspec(1,2,wspace=.60,width_ratios=[1.,1.15])
    heat=fig.add_subplot(side[0,0])
    sources=fig.add_subplot(side[0,1])
    path=fig.add_subplot(layout[0,1])
    logical=('A','B','C','Sigmoid')
    display=('+A','+B','+C','Ours')
    nums=np.array([[r['correction']['pooled_jaccard'][a][b]['jaccard'] for b in logical] for a in logical])
    heat.imshow(nums,cmap='GnBu',vmin=0,vmax=1)
    heat.set_anchor('N')
    heat.set_xticks(range(4),display)
    heat.set_yticks(range(4),display)
    for i in range(4):
        for j in range(4):
            heat.text(j,i,f'{nums[i,j]:.3f}',ha='center',va='center',color='white' if nums[i,j]>.7 else INK,fontsize=10)
    for spine in heat.spines.values():
        spine.set_visible(False)
    panel(heat,'(a) 纠错集合重叠')
    heat.set_xlabel('Jaccard')
    dec=r['correction']['pooled_breakdown']
    keys=('only_A','only_B','only_C','shared','new_final')
    names=('仅 A','仅 B','仅 C','多模块共同','终版独有')
    y=np.arange(len(keys))
    totals=np.array([dec[k]['total'] for k in keys])
    kept=np.array([dec[k]['retained_by_final'] for k in keys])
    sources.barh(y,kept,color=TEAL,height=.62,label='终版也修对')
    sources.barh(y,totals-kept,left=kept,color='#DBE4E8',height=.62,label='终版未保留')
    for i,n in enumerate(totals):
        sources.text(n+max(totals)*.027,i,f'{n:,}',va='center',fontsize=8.5)
    sources.set_yticks(y,names)
    sources.invert_yaxis()
    sources.set_xlim(0,max(totals)*1.25)
    sources.set_xlabel('样本数')
    sources.legend(loc='upper center',bbox_to_anchor=(.5,-.21),frameon=False,fontsize=9)
    style(sources,'x')
    ext=metric_lookup(r['extended']['aggregate'],'model')
    for m,col,marker,label in [('reverse_collision',ORANGE,'o','同事件反向碰撞率'),
                               ('non_top1_partner_acc',TEAL,'s','偏离搭档 Top-1 准确率'),
                               ('shortcut_error_rate',BLUE,'D','偏离组错误中猜搭档 Top-1')]:
        curve(path,np.arange(len(PATHOLOGY)),[ext[k,][m] for k in PATHOLOGY],col,label,marker)
    path.set_xticks(range(len(PATHOLOGY)),['Baseline','+A','+B','+C','+B+C','Unified Ours'])
    path.set_ylabel('测试集比例（%）')
    panel(path,'(b) 反向碰撞与搭档捷径')
    path.legend(loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,fontsize=9,ncol=2)
    style(path)
    return fig


def fig8(plt,r):
    fig,axes=plt.subplots(2,2,figsize=(14.0,8.6),sharey=True)
    fig.subplots_adjust(left=.075,right=.97,bottom=.13,top=.855,hspace=.66,wspace=.23)
    levels=('Baseline','A','B','C','Sigmoid')
    for ax,case in zip(axes.ravel(),r['cases']['cases']):
        u=case['drug_u_name'] or case['drug_u_id']
        v=case['drug_v_name'] or case['drug_v_id']
        title=f"({chr(96+case['case'])}) {case['theme']}  ·  {u} → {v}"
        ax.set_title(title,loc='left',fontweight='bold',pad=25,color=INK)
        target='有靶点' if case['target_annotated'] else '无靶点'
        caption=f"{case['drug_u_id']} → {case['drug_v_id']}  |  {case['group']} · {target}  |  $s_{{max}}$={case['smax']:.3f}  ·  $w$={case['weight']:.3f}"
        ax.text(0,1.015,caption,va='bottom',transform=ax.transAxes,fontsize=9,color=GRAY)
        truth=np.array([case['probabilities'][k]['true'] for k in levels])*100
        wrong=np.array([case['probabilities'][k]['wrong'] for k in levels])*100
        for values,color,label,marker,ls in [(truth,TEAL,'真实事件','o','-'),
                                             (wrong,ORANGE,'基线错猜事件','s','--')]:
            ax.plot(range(5),values,color=color,lw=2.1,ls=ls,marker=marker,ms=5,label=label)
        ax.set_xticks(range(5),['Baseline','+A','+B','+C','Unified Ours'])
        ax.set_ylim(-3,116)
        ax.set_yticks([0,20,40,60,80,100])
        ax.set_ylabel('预测概率（%）')
        ax.text(.01,.97,f"E{case['true_event']}（真实）  /  E{case['wrong_event']}（错猜）",
                transform=ax.transAxes,va='top',fontsize=9,color=INK,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.92,pad=2))
        style(ax)
    fig_legend(fig,axes[0,0].get_legend_handles_labels(),2,.02)
    return fig


def figures(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font=next(name for name in ('Microsoft YaHei','SimHei','DejaVu Sans')
              if any(f.name==name for f in font_manager.fontManager.ttflist))
    plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42,
                        'ps.fonttype':42,'font.size':10.5,'axes.titleweight':'bold','figure.facecolor':'white',
                        'text.color':'#20323D','axes.labelcolor':'#20323D','xtick.color':'#20323D',
                        'ytick.color':'#20323D','axes.spines.top':False,'axes.spines.right':False})
    result=[]
    for i,(name,draw) in enumerate(zip(FIGURES,(fig1,fig2,fig3,fig4,fig5,fig6,fig7,fig8)),1):
        fig=draw(plt,report)
        basename=OUTPUT/'figures'/f'fig{i}_{name}'
        png,pdf=basename.with_suffix('.png'),basename.with_suffix('.pdf')
        fig.savefig(png,dpi=300)
        fig.savefig(pdf)
        plt.close(fig)
        with Image.open(png) as image:
            size=image.size
            dpi=image.info['dpi']
            image.verify()
        if any(abs(v-300)>1. for v in dpi) or min(size)<1200:
            raise ValueError(f'Low resolution export {png}')
        info=shutil.which('pdfinfo')
        if info:
            page=subprocess.run([info,str(pdf)],check=True,capture_output=True).stdout
            if b'Pages:' not in page or pdf.stat().st_size<1000:
                raise ValueError(f'Invalid PDF export {pdf}')
        elif not pdf.read_bytes().startswith(b'%PDF-'):
            raise ValueError(f'Invalid PDF header {pdf}')
        result.append(dict(png=str(png),pdf=str(pdf),font=font,dpi=list(dpi),pixels=list(size),
                           png_sha256=sha(png),pdf_sha256=sha(pdf)))
        say(f'Figure {i} verified: {size[0]} x {size[1]}')
    return result


def markdown(r):
    def row(values):
        return '| '+' | '.join(map(str,values))+' |'

    def table(columns,rows):
        return [row(columns),row(['---']*len(columns)),*(row(values) for values in rows)]

    def mp(q,factor=100,signed=False,places=2):
        if q['mean'] is None:
            return '—'
        value=f"{factor*q['mean']:{'+' if signed else ''}.{places}f}"
        return value if q['std'] is None else f"{value} ± {factor*q['std']:.{places}f}"

    f=metric_lookup(r['extended']['aggregate'],'model')
    m=r['extended']['aggregate'][-1]
    class_counts=r['per_class']['counts']['All']
    ceiling=max(v['max_metric_error'] for v in r['source_checks']['forward'])
    lines=['# Stage 8 · 实验过程分析','',
           'DrugBank 86 类单药冷启动，3 颗冻结种子。诊断从归档分数、训练日志或冻结检查点推理复算。'
           ' 外层超参数扫描只用于敏感性诊断，主结果保持内层锁定配置。'
           ' 数字按种子计算后等权汇总，± 为样本标准差。','',
           f'27 份归档模型分数的 F1 / AP / Recall 对照最大绝对误差为 {ceiling:.2g}。','',
           '## 指标全景','']
    columns=[('AUPR','Macro-AP'),('F1','Macro-F1'),('macro_recall','Macro-Recall'),
             ('macro_precision','Macro-Precision'),('weighted_f1','Weighted-F1'),
             ('top1','Top-1 / Micro-F1'),('top3','Top-3'),('top5','Top-5'),('macro_roc_auc','Macro-ROC-AUC'),
             ('ece15','ECE15'),('brier','Multiclass Brier'),('nll','NLL'),
             ('reverse_collision','反向同事件碰撞'),('non_top1_partner_acc','偏离搭档 Top-1 准确率'),
             ('shortcut_error_rate','偏离组错误中猜搭档 Top-1')]
    lines.extend(table(['指标',*[LABEL[k] for k in MODELS],'终版配对 Δ'],
        ([label,*[mp(f[k,][metric],scale,places=places) for k in MODELS],
          mp(m['paired_delta'][metric],scale,True,places)] for metric,label in columns
         for scale,places in (((1,4) if metric in ('brier','nll') else (100,2)),))))
    lines.extend(['','除 Brier 和 NLL 外，指标为百分比，配对差为百分点。Top-1 在单标签任务等于 Micro-F1。'
                  ' 反向诊断对交换后的输入重新构造方向检索与角色先验。','',
                  '## 类别收益与概率校准','',
                  f"AP 正增益 **{class_counts['delta_ap_positive']}/86** 类，其中 **{class_counts['delta_ap_gt_10pp']}** 类大于 +10 pp。"
                  f" F1 正增益 **{class_counts['delta_f1_positive']}/86** 类，其中 **{class_counts['delta_f1_gt_10pp']}** 类大于 +10 pp。"
                  ' 10 pp 为描述性阈值。',''])
    lines.extend(table(['频次组','类数','AP > 0','AP > 10 pp','F1 > 0','F1 > 10 pp'],
        ([g,r['per_class']['counts'][g]['events'],r['per_class']['counts'][g]['delta_ap_positive'],
          r['per_class']['counts'][g]['delta_ap_gt_10pp'],r['per_class']['counts'][g]['delta_f1_positive'],
          r['per_class']['counts'][g]['delta_f1_gt_10pp']] for g in ('Head','Middle','Tail'))))
    lines.extend(['','## 相似度响应与超参数','',
                  '相似度桶使用同搭档同方向候选最大值，G1/G2/G3 沿用全训练药相似度。'
                  ' 无邻居样本进入首桶，检索权重为零。',''])
    s=metric_lookup(r['similarity']['aggregate'],'model','bin')
    lines.extend(table(['桶','平均样本数','检索可用平均数','终版 AP','终版 ΔAP','终版 F1','终版 ΔF1'],
        ([f'{BINS[i]:.2f}–{BINS[i+1]:.2f}',mp(z['rows'],1,places=1),mp(z['rows_with_retrieval'],1,places=1),
           mp(z['AUPR']),mp(z['delta_AUPR'],signed=True),mp(z['F1']),mp(z['delta_F1'],signed=True)]
         for i in range(len(BINS)-1) for z in (s['Sigmoid',i],))))
    lines.extend(['','门控斜率、拐点二维网格与单因素扫描见 tables/sensitivity.csv。'
                  ' 下表记录各内层锁定点邻域中相对锁定点的外层指标变化。'
                  ' 邻域为拐点差不超过 0.10、斜率差不超过 4。',''])
    lines.extend(table(['Seed','格点数','ΔF1 范围（pp）','ΔAP 范围（pp）'],
        ([item['seed'],item['cells'],*[f'{100*low:+.2f} 至 {100*high:+.2f}' if low is not None else '—'
           for low,high in item['ranges'].values()]] for item in r['sensitivity']['near_lock'])))
    lines.extend(['',
                  '## 缺失靶点切片',''])
    v=metric_lookup(r['missing']['aggregate'],'slice','target','model')
    lines.extend(table(['切片','冷药靶点','Baseline F1 / AP','终版 F1 / AP','终版 ΔF1 / ΔAP'],
        ([g,t,f"{mp(a['F1'])} / {mp(a['AUPR'])}",f"{mp(b['F1'])} / {mp(b['AUPR'])}",
          f"{mp(b['delta_F1'],signed=True)} / {mp(b['delta_AUPR'],signed=True)}"]
         for g in ('All','G1','G2','G3') for t in ('annotated','missing')
         for a,b in [(v[g,t,'Baseline'],v[g,t,'Sigmoid'])])))
    lines.extend(['','## 表征与纠错互补','',
                  '表征用 Seed 42 的冻结检查点逐对推理，先汇总六层虚拟分子节点读出，再按冷药汇总测试行。'
                  ' Silhouette 与 Davies–Bouldin 的主统计在归一化 128 维空间计算。'
                  ' 主事件和案例都用于描述外层结果。',''])
    lines.extend(table(['配置','Silhouette 128D','Davies–Bouldin 128D','靶点组质心余弦','跨组 1-NN'],
        ([LABEL[k],f"{value['silhouette_128d']:.3f}",f"{value['davies_bouldin_128d']:.3f}",
          f"{value['missing_centroid_cosine']:.3f}",f"{100*value['mixed_1nn']:.2f}%"]
         for k,value in r['embeddings']['per_model'].items())))
    lines.extend(['',f"按组大小随机混合的跨组 1-NN 参照为 {100*r['embeddings']['random_mixing']:.2f}%。",''])
    keys=('A','B','C','Sigmoid')
    jac=r['correction']['pooled_jaccard']
    lines.extend(table(['配置',*[LABEL[k] for k in keys]],
        ([LABEL[k],*[f"{jac[k][j]['jaccard']:.3f}" for j in keys]] for k in keys)))
    lines.extend(['','纠错以种子和测试行号为单位，仅统计 Baseline 预测出错的行。',''])
    lines.extend(table(['纠错来源','样本数','终版也修对'],
         ([label,r['correction']['pooled_breakdown'][k]['total'],r['correction']['pooled_breakdown'][k]['retained_by_final']]
          for k,label in [('only_A','仅 A'),('only_B','仅 B'),('only_C','仅 C'),('shared','多模块共同'),('new_final','终版独有')])))
    lines.extend(['','## 四组真实案例',''])
    for c in r['cases']['cases']:
        u=c['drug_u_name'] or c['drug_u_id']
        v=c['drug_v_name'] or c['drug_v_id']
        lines.extend([f"### 案例 {c['case']} · {c['theme']}",'',
            f"{u}（{c['drug_u_id']}）→ {v}（{c['drug_v_id']}）。真实 E{c['true_event']}，基线错猜 E{c['wrong_event']}。"
            f" {c['true_event_zh'] or c['true_event_en']} $s_{{max}}={c['smax']:.3f}$，门控 $w={c['weight']:.3f}$。"
            f" 真类概率 {c['probabilities']['Baseline']['true']*100:.2f}% → {c['probabilities']['Sigmoid']['true']*100:.2f}%。",''])
    lines.extend(['案例按预设条件从真实冷启动测试行筛选。药名用于展示，靶点状态来自冻结 Bio2RDF 词源。','',
                  '## 图表',''])
    for i,name in enumerate(FIGURES,1):
        lines.append(f'- Fig. {i} [PNG](figures/fig{i}_{name}.png) · [PDF](figures/fig{i}_{name}.pdf)')
    return '\n'.join(lines)+'\n'
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--compute-only',action='store_true')
    mode.add_argument('--figures-only',action='store_true')
    args=parser.parse_args()
    for name in ('tables','cases','figures'):
        (OUTPUT/name).mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        report=read(OUTPUT/'summary.json') if args.figures_only else analyze()
        if not args.compute_only:
            add_curve_data(report)
            report['figures']=figures(report)
            save_json(OUTPUT/'summary.json',report)
            (OUTPUT/'summary.md').write_text(markdown(report),encoding='utf-8')
            say(f'Stage 8 completed at {OUTPUT}')


if __name__=='__main__':
    main()

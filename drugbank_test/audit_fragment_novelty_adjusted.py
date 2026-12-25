"""P1.4 controls for cached-fragment combinational novelty on frozen predictions."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, f1_score

from train_ddi86 import SA_DDI, audit_split, write_json


HEAVY_ATOM_CALIPER = 4


def match_drugs(frame, left, right, caliper=HEAVY_ATOM_CALIPER):
    """Maximize the number of matches, then minimize heavy atom distance."""
    drugs = frame.drop_duplicates('drug').sort_values('drug')
    a = drugs[drugs.group.eq(left)].reset_index(drop=True)
    b = drugs[drugs.group.eq(right)].reset_index(drop=True)
    distance = np.abs(a.heavy_atoms.to_numpy()[:, None]-b.heavy_atoms.to_numpy())
    eligible = (a.fragment_types.to_numpy()[:, None]==b.fragment_types.to_numpy()) & (distance<=caliper)
    unmatched_cost = (len(a)+1)*(caliper+1)
    real_cost = np.where(eligible,distance,2*unmatched_cost)
    cost = np.column_stack([real_cost,np.full((len(a),len(a)),unmatched_cost)])
    i,j = linear_sum_assignment(cost)
    keep = j<len(b)
    i,j=i[keep],j[keep]
    assert eligible[i,j].all()
    return pd.DataFrame(dict(
        match_id=np.arange(len(i)), left_drug=a.drug.iloc[i].to_numpy(), right_drug=b.drug.iloc[j].to_numpy(),
        fragment_types=a.fragment_types.iloc[i].to_numpy(), left_heavy_atoms=a.heavy_atoms.iloc[i].to_numpy(),
        right_heavy_atoms=b.heavy_atoms.iloc[j].to_numpy(), absolute_atom_gap=distance[i,j]))


def matched_metrics(frame, prob, left, right, seed, replicates, out, *, both=True):
    from p14_aligned_metrics import compare_groups
    matches=match_drugs(frame,left,right)
    matches.to_csv(out/f'matches-{left}-{right}.csv',index=False)
    selected=matches.melt(id_vars='match_id',value_vars=['left_drug','right_drug'],value_name='drug')
    assert selected.drug.is_unique
    selected=selected.set_index('drug').match_id
    keep=frame.drug.isin(selected.index)
    subset=frame.loc[keep].copy()
    subset['match_id']=subset.drug.map(selected)
    support=dict(
        matched_drug_pairs=len(matches),
        caliper=HEAVY_ATOM_CALIPER,
        median_absolute_heavy_atom_gap=float(matches.absolute_atom_gap.median()) if len(matches) else None,
        mean_heavy_atom_gap_left_minus_right=float(
            (matches.left_heavy_atoms-matches.right_heavy_atoms).mean()) if len(matches) else None)
    if len(matches)<2:
        return support
    if both:
        support['molecule_only']=compare_groups(subset,prob[keep.to_numpy()],left,right,seed,
                                                matched=True,replicates=replicates)
    support['molecule_and_event']=compare_groups(subset,prob[keep.to_numpy()],left,right,seed,
        matched=True,standardize_events=True,replicates=replicates)
    return support


def prepare_frame(p1_dir, saved, train, test):
    frame=pd.read_csv(p1_dir/'test-pair-groups.csv',
        usecols=['row','drug','drug_id_head','drug_id_tail','cold_role','group','fragment_types','heavy_atoms',
                 'fragment_pairs','seen_fragment_pairs','complete_combo_novel'])
    np.testing.assert_array_equal(frame.row,saved['row'])
    np.testing.assert_array_equal(frame.row,test.index)
    np.testing.assert_array_equal(frame.drug_id_head,test.ID1)
    np.testing.assert_array_equal(frame.drug_id_tail,test.ID2)
    np.testing.assert_array_equal(saved['y'],test.Y)
    frame.loc[frame.group.eq('G1') & frame.complete_combo_novel.eq(False),'group']='G1a'
    frame.loc[frame.group.eq('G1') & frame.complete_combo_novel.eq(True),'group']='G1b'
    assert not frame.group.eq('G1').any()
    frame['novelty']=(frame.fragment_pairs-frame.seen_fragment_pairs)/frame.fragment_pairs.replace(0,np.nan)
    frame['partner']=np.where(frame.cold_role.eq('head'),frame.drug_id_tail,frame.drug_id_head)
    frame['event']=saved['y']
    frame['train_event_support']=np.bincount(train.Y,minlength=86)[saved['y']]
    prob=saved['p']
    np.testing.assert_allclose(prob.sum(1),1,atol=2e-6,rtol=0)
    frame['true_probability']=prob[np.arange(len(frame)),frame.event]
    frame['correct']=(prob.argmax(1)==frame.event).astype(float)
    return frame,prob


def point_summary(frame, prob):
    items=[]
    for group, ids in frame.groupby('group').indices.items():
        y=frame.event.to_numpy()[ids]
        events=np.unique(y)
        p=prob[ids]
        cohort=frame.iloc[ids]
        items.append(dict(group=group,drugs=cohort.drug.nunique(),pairs=len(cohort),events=len(events),
            f1=f1_score(y,p.argmax(1),labels=events,average='macro',zero_division=0),
            ap=float(np.mean([average_precision_score(y==c,p[:,c]) for c in events])),
            correct=float(cohort.correct.mean()),true_probability=float(cohort.true_probability.mean())))
    return items


def run(original,p1,predictions,out,replicates):
    from dataset import load_drug_type_data, split_single_cold_drug_types
    from p14_aligned_metrics import compare_groups
    from p14_regression import regression

    rows,_,_=load_drug_type_data(SA_DDI/'data/drugbank.tab',
                                 SA_DDI/'data/preprocessed/drugbank/drug_data.pkl')
    for seed in (0,1):
        splits,source=split_single_cold_drug_types(rows,seed)
        reference=json.loads((original/f'seed-{seed}'/'split.json').read_text())
        assert audit_split(splits,source)==reference
        score_path=predictions/f'split-{seed}'/f'init-{seed}/B/scores.npz'
        with np.load(score_path) as saved:
            frame,prob=prepare_frame(p1/f'split-{seed}',saved,splits[0],splits[2])
        baseline=np.argmax(prob,axis=1)
        original_score=json.loads((original/f'seed-{seed}'/'metrics.json').read_text())
        np.testing.assert_allclose(f1_score(frame.event,baseline,average='macro'),
                                   original_score['test']['F1'],atol=1e-5,rtol=0)
        dest=out/f'split-{seed}'
        dest.mkdir(parents=True,exist_ok=True)
        frame[['row','drug','group','novelty','fragment_types','heavy_atoms','cold_role',
               'complete_combo_novel']].to_csv(dest/'analysis-groups.csv',index=False)
        pd.DataFrame(point_summary(frame,prob)).to_csv(dest/'group-point-metrics.csv',index=False)
        pooled=frame.assign(group=frame.group.replace({'G1a':'G1','G1b':'G1'}))
        primary=matched_metrics(pooled,prob,'G1','G2',seed,replicates,dest)
        print(seed,'P1.4.1',primary['matched_drug_pairs'],'matched drug pairs',flush=True)
        event=compare_groups(pooled,prob,'G1','G2',seed,standardize_events=True,replicates=replicates)
        conditional=frame[frame.group.isin(['G1a','G1b','G2'])]
        coefficients=regression(conditional,seed,replicates=replicates)
        secondary={}
        for a,b in [('G1a','G1b'),('G2','G3')]:
            secondary[f'{a}-{b}']=dict(
                event_only=compare_groups(frame,prob,a,b,seed,standardize_events=True,replicates=replicates),
                matched=matched_metrics(frame,prob,a,b,seed,replicates,dest,both=False))
        write_json(dest/'results.json',dict(complexity_match=primary,event_standardized=event,
                                              regression=coefficients,secondary=secondary))
        print(seed,'P1.4 complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('original','p1','predictions','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--replicates',type=int,default=1000)
    args=parser.parse_args()
    sys.path.insert(0,str(SA_DDI))
    run(args.original,args.p1,args.predictions,args.out,args.replicates)

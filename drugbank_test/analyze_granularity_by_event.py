"""Per-event granularity comparisons on archived predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ('A','B','C','C-shuffle')


def metrics(tp, actual, predicted):
    return np.stack([tp/np.maximum(predicted,1),tp/np.maximum(actual,1),
                     2*tp/np.maximum(actual+predicted,1)],axis=-1)


def class_metrics(y, pred):
    tp=np.bincount(y[y==pred],minlength=86)
    return metrics(tp,np.bincount(y,minlength=86),np.bincount(pred,minlength=86))


def bootstrap(y,pred,groups,weights):
    def weighted(mask,labels):
        counts=np.bincount(groups[mask]*86+labels[mask],minlength=weights.shape[1]*86)
        return weights@counts.reshape(-1,86)
    rows=np.ones(len(y),dtype=bool)
    return metrics(weighted(y==pred,y),weighted(rows,y),weighted(rows,pred))


def analyze(root,legacy,labels):
    detail, contrasts, nominated = [], [], []
    test_results, val_results = {}, {}
    for split in (0,1):
        original=legacy/f'seed-{split}'
        layout=root/f'split-{split}'
        for init in (split,split+100):
            for arm in ARMS:
                path=original/arm if init==split and arm!='C-shuffle' else layout/f'init-{init}'/arm
                if not (path/'scores.npz').exists():
                    continue
                key=(split,init,arm)
                with np.load(path/'scores.npz') as saved:
                    y,pred=saved['y'],saved['p'].argmax(1)
                    x=class_metrics(y,pred)
                    for i,(precision,recall,f1) in enumerate(x):
                        detail.append((split,init,arm,i+1,int((y==i).sum()),int((pred==i).sum()),precision,recall,f1))
                    test_results[key]=x
                    if not (layout/'evaluation_rows.npz').exists():
                        continue
                    with np.load(layout/'evaluation_rows.npz') as ref:
                        np.testing.assert_array_equal(saved['row'],ref['test'])
                        np.testing.assert_array_equal(y,ref['test_y'])
                validation=path/'validation_predictions.npz'
                if validation.exists():
                    with np.load(validation) as pv, np.load(layout/'evaluation_rows.npz') as ref:
                        np.testing.assert_array_equal(pv['row'],ref['validation'])
                        val_results[key]=class_metrics(pv['y'],pv['pred'])
    detail_table = pd.DataFrame(detail,columns=['split','init','arm','event','support','predicted','precision','recall','f1'])
    detail_table['event_description'] = detail_table.event.map(labels)
    detail_table.to_csv(root/'per_event.csv',index=False)
    required={(s,i,a) for s in (0,1) for i in (s,s+100) for a in ARMS}
    if not required<=set(val_results):
        print(f'{len(test_results)} test and {len(val_results)} validation runs available',flush=True)
        return
    summary=[]
    for split in (0,1):
        with np.load(root/f'split-{split}'/'evaluation_rows.npz') as ref:
            drugs,group=np.unique(ref['drug'],return_inverse=True)
            y=ref['test_y']
            support=np.bincount(y,minlength=86)
        rng=np.random.default_rng(341+split)
        weights=np.vstack([np.ones(len(drugs)),rng.multinomial(len(drugs),np.full(len(drugs),1/len(drugs)),size=1000)])
        draws={}
        for init in (split,split+100):
            for a in ARMS:
                path=legacy/f'seed-{split}'/a if init==split and a!='C-shuffle' else root/f'split-{split}/init-{init}/{a}'
                with np.load(path/'scores.npz') as p:
                    draws[init,a]=bootstrap(y,p['p'].argmax(1),group,weights)
                np.testing.assert_allclose(draws[init,a][0],test_results[split,init,a])
        for a,b in [('B','A'),('C','A'),('C','B'),('C','C-shuffle')]:
            ds=[draws[i,a]-draws[i,b] for i in (split,split+100)]
            pooled=np.mean(ds,axis=0)
            for i in range(86):
                for j,name in enumerate(('precision','recall','f1')):
                    v=pooled[:,i,j]
                    contrasts.append((split,a,b,i+1,int(support[i]),name,ds[0][0,i,j],ds[1][0,i,j],v[0],
                                      *np.quantile(v[1:],[.025,.975])))
            low=np.argsort(np.mean([val_results[split,i,'A'][:,1] for i in (split,split+100)],axis=0),kind='stable')[:22]
            original_low = np.argsort(val_results[split,split,'A'][:,1],kind='stable')[:22]
            for name, index, metric in [
                ('macro_f1',slice(None),2),('low_recall',low,1),('original_low_recall',original_low,1)]:
                v = pooled[:,index,metric].mean(1)
                summary.append(dict(split=split,compare=f'{a}-{b}',metric=name,delta=float(v[0]),
                                    by_init=[float(d[0,index,metric].mean()) for d in ds],
                                    ci=np.quantile(v[1:],[.025,.975]).tolist()))
    # Nominate a unique F1 winner only when all four validation runs agree.
    runs=[(s,i) for s in (0,1) for i in (s,s+100)]
    for e in range(86):
        winners=[]
        for s,i in runs:
            val=np.array([val_results[s,i,a][e,2] for a in ARMS[:3]])
            best=val.argmax()
            winners.append(ARMS[best] if (val==val[best]).sum()==1 else '')
        if len(set(winners))!=1 or not winners[0]:
            continue
        a=winners[0]
        margins=[test_results[s,i,a][e,2]-max(test_results[s,i,b][e,2] for b in ARMS[:3] if b!=a) for s,i in runs]
        nominated.append(dict(event=e+1,arm=a,test_win_all=all(v>0 for v in margins),
                              s0_i0=margins[0],s0_i100=margins[1],s1_i1=margins[2],s1_i101=margins[3]))
    pd.DataFrame(contrasts,columns=['split','arm','control','event','support','metric','init_original','init_repeat','mean','lo','hi']).to_csv(root/'paired_event_differences.csv',index=False)
    nominations = pd.DataFrame(nominated,columns=['event','arm','test_win_all','s0_i0','s0_i100','s1_i1','s1_i101'])
    nominations['event_description'] = nominations.event.map(labels)
    nominations.to_csv(root/'validation_nominated.csv',index=False)
    (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('legacy',type=Path)
    p.add_argument('drugbank',type=Path)
    args=p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    events = pd.read_csv(args.drugbank, sep='\t', usecols=['Y','Map']).drop_duplicates()
    assert len(events) == 86 and events.Y.nunique() == 86
    analyze(args.root,args.legacy,events.set_index('Y')['Map'])



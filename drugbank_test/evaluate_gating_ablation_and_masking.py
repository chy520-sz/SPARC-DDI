"""DB86 inner grouped CV and paired cluster audit. Run with Python -B."""
import sys
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from evaluate_slice_and_db519_nonparam import a, ROOT, TAB, SEEDS, aligned, metrics, Path

gate = a.gate
OUT = ROOT/'paper-rebuttal-audit/gating'
H,P,U,S,C,N,D = ('HDN[ce]', 'P10[ce]', 'Uniform-5','Static-Global[ce]',
                 'Context-Gated[ce]', 'Static-Global[nonparam]', 'Context-Gated[nonparam]')
AC, AD = 'Archived-4CV[ce]', 'Archived-4CV[nonparam]'
BASE = [H,P,U,S,C]
MODELS = BASE+[N,D,AC,AD]
REPS = {0:1,30:5,50:5,100:1}


def inputs(streams, key):
    x = gate.StackInputs(streams, 'nonparam_stack' if key in [N,D,AD] else 'meta_stack')
    if key in [S,N]:
        x.features = x.features[:,:0]
        x.names = []
    return x


def predict(streams, fits):
    out = {H:streams.scores['HDN'], P:streams.scores['P10']}
    for key in [U,*fits]:
        x = inputs(streams,key)
        logits = np.zeros(x.active.shape)
        if key != U:
            model = fits[key]
            assert model['features']==x.names and model['experts']==list(x.experts)
            design = x.design(slice(None),np.asarray(model['center']),np.asarray(model['scale']))
            logits = design @ model['coefficients']
        w = softmax(np.where(x.active,logits,-np.inf),axis=1)
        assert not w[~x.active].any()
        out[key] = np.einsum('nk,nke->ne',w,x.p)
        np.testing.assert_allclose(out[key].sum(1),1,atol=1e-6,rtol=0)
        if key in [C,S,AC]:
            out['w'+key] = w
    return out


def masks(seed, annotated):
    result = {}
    for rate,n in REPS.items():
        result[rate] = [sorted(np.random.default_rng([3107,seed,rate,i]).choice(
            annotated,round(len(annotated)*rate/100),replace=False).tolist()) for i in range(n)]
    return result


def prepare():
    sys.path.insert(1,str(a.SA_DDI))
    from dataset import load_drug_type_data, split_single_cold_drug_types
    lock = a.read_json(a.outer.P10/'split-lock.json')
    files = lock['mechanism_files']
    channels,prov,_ = a.bio2rdf(Path(files[0]['path']).parent)
    assert files==prov['files'] and a.outer.fingerprint(TAB)['sha256']==lock['source_data_sha256']
    profiles = channels['bio2rdf_target']['profiles']
    rows,_,_ = load_drug_type_data(TAB,TAB.parent/'preprocessed/drugbank/drug_data.pkl')
    fps,sizes = a.outer.chemistry(a.outer.drug_ids(rows))
    fusion = a.read_json(a.outer.P10/'fusion-lock.json')
    for seed in SEEDS:
        name = f'seed-{seed}'
        print(name,'inner CV')
        parts,source = split_single_cold_drug_types(rows,seed)
        assert a.refit.audit_split(parts,source)==a.read_json(a.outer.frozen_split(seed))
        train,warm,test = parts
        selected = a.read_json(gate.BASE/name/'results.json')['validation']
        bank,_,cold,inner = a.refit.make_inner_split(train,warm,test,seed)
        arm = (a.refit.OUT if seed==42 else ROOT/'ce-refit/inner')/name/'ce'
        inner['outer_split_lock'] = a.outer.fingerprint(a.outer.frozen_split(seed))
        assert inner==a.read_json(arm/'inner-split.json')
        known = a.outer.drug_ids(bank)
        keep = (cold.ID1.isin(known)^cold.ID2.isin(known)).to_numpy()
        p, = aligned(arm/'inner-cold-val-scores.npz',cold,'p')
        cal = cold.loc[keep]
        fr,_ = gate.group_test_drugs(bank,cal,fps,sizes)
        assert not set(cal.index)&set(test.index)
        assert not (a.outer.drug_ids(test)-a.outer.drug_ids(train)) & (known|a.outer.drug_ids(cal))
        assert not a.pairs(test)&(a.pairs(train)|a.pairs(warm))
        stream = gate.replay(bank,cal[['ID1','ID2']],p[keep].astype(float),fps,sizes,profiles,selected,fusion,fr)
        ids = fr.drug.to_numpy(str)
        folds = [np.isin(ids,f) for f in np.array_split(
            np.random.default_rng([8461,seed]).permutation(np.unique(ids)),5)]
        audit = gate.audit_folds(cal,fr,folds)
        fits,cv = {},{}
        for k in (S,C,N,D):
            fits[k],cv[k] = a.refit.fit_gate(inputs(stream,k),cal.Y.to_numpy(),
                                             gate.class_counts(bank.Y.to_numpy()),folds,'linear')
        del stream
        gates, = [r['gates'] for r in a.read_json(a.OUT/name/'results.json')['coverage']
                  if r['panel']=='full' and r['condition']=='target']
        fits[AC],fits[AD] = gates[a.META]['model'],gates[a.NON]['model']
        print(name,{k:v['l2'] for k,v in fits.items()})
        frame,_ = gate.group_test_drugs(train,test,fps,sizes)
        drug = frame.drug.to_numpy(str)
        annotated = sorted(d for d in np.unique(drug) if profiles.get(d))
        draws = masks(seed,annotated)
        hdn,p10 = aligned(a.outer.FROZEN/name/'hdn-arms/test-scores.npz',test,'HDN','P10')
        ce, = aligned(ROOT/'ce-refit/db86'/name/'ce/test-scores.npz',test,a.KEY)
        def replay(removed):
            removed = set(removed)
            assert removed.isdisjoint(a.outer.drug_ids(train))
            mapping = {d:v for d,v in profiles.items() if d not in removed}
            return gate.replay(train,test[['ID1','ID2']],hdn,fps,sizes,mapping,selected,fusion,frame)
        full = replay([])
        empty = replay(annotated)
        assert not empty.target.any() and not empty.features[:,[8,10]].any()
        assert not empty.active[:,0].any()
        # The propagation graph contains only training drugs. Each cold query is independent.
        # Check a literal partial replay against both endpoints before reusing their rows.
        drop = draws[30][0]
        direct = replay(drop)
        choose = np.isin(drug,drop)
        for attr in ('target','active','features','chemical'):
            truth = getattr(direct,attr)
            np.testing.assert_allclose(truth,np.where(choose if truth.ndim==1 else choose[:,None],
                                       getattr(empty,attr),getattr(full,attr)),rtol=0,atol=1e-12)
        for k,v in direct.scores.items():
            np.testing.assert_allclose(v,np.where(choose[:,None],empty.scores[k],full.scores[k]),rtol=0,atol=1e-12)
        del direct
        first,last = predict(full,fits),predict(empty,fits)
        # Match frozen_predictions: chemical fallback multiplies the original
        # float32 HDN directly, not a float64 intermediate from the target arm.
        for scores,stream in [(first,full),(last,empty)]:
            use = stream.chemical & ~stream.target
            alpha = fusion['chemical']['weight']
            scores[P][use] = (1-alpha)*hdn[use]+alpha*stream.scores['p10_lookup'][use]
        np.testing.assert_allclose(first[AC],ce,atol=1e-7,rtol=0)
        np.testing.assert_allclose(first[P],p10,atol=1e-7,rtol=0)
        first[P] = p10
        last[P][~full.target] = p10[~full.target]
        counts = gate.class_counts(train.Y.to_numpy())
        np.savez(OUT/(name+'.npz'),row=test.index.to_numpy(),y=test.Y.to_numpy(),drug=drug,
                 group=frame.group.to_numpy(str),has=full.target,tail=counts<=np.quantile(counts,.25),
                 **first,**{'masked_'+k:v for k,v in last.items() if k in BASE+[AC]})
        info = dict(folds=audit,models=fits,cv=cv,annotated=annotated,masked=draws)
        (OUT/(name+'.json')).write_text(json.dumps(info,default=lambda x:x.item()),encoding='utf8')
        del first,last,full,empty
        print(name,'validated endpoints')


AB = ['macro_f1','macro_ap','accuracy','tail_recall','tail_f1']
MS = AB[:3]+['G3_macro_f1']


def extra(y,p,ix,w,tail=None):
    pred = p.argmax(1)
    ok = y==pred
    def mass(label, mask):
        return w @ np.bincount(ix[mask]*86+label[mask],minlength=w.shape[1]*86).reshape(-1,86)
    actual,guess,tp = mass(y,slice(None)),mass(pred,slice(None)),mass(y,ok)
    use = actual[0]>0
    if tail is not None:
        use &= tail
    if not use.any():
        return np.full((len(w),2),np.nan)
    return 100*np.column_stack(((tp[:,use]/actual[:,use]).mean(1),
                                (2*tp[:,use]/(actual+guess)[:,use]).mean(1)))


def score_seed(seed,all_ids,shared,abl,stress,weights):
    name = f'seed-{seed}'
    info = a.read_json(OUT/(name+'.json'))
    with np.load(OUT/(name+'.npz')) as data:
        z = {k:data[k] for k in data.files}
    y,drug,g,h = (z[k] for k in ('y','drug','group','has'))
    drugs,ix = np.unique(drug,return_inverse=True)
    loc = np.searchsorted(all_ids,drugs)
    np.testing.assert_array_equal(np.asarray(all_ids)[loc],drugs)
    w = shared[:,loc]
    g3 = g=='G3'
    slices = {'All':np.ones(len(y),bool),**{k:g==k for k in ['G1','G2','G3']},
              'has_target=True':h,'has_target=False':~h,'G3 & has_target=False':g3&~h}
    for sl,take in slices.items():
        print(seed,sl)
        for k in MODELS:
            v = w[:1] if k in [H,U] else w
            args = y[take],z[k][take],ix[take],v
            scores = np.column_stack((metrics(*args),extra(*args,z['tail'])))
            abl.setdefault((sl,k),[]).append(scores)
    groups = {f'{group} & has_target={flag}':(g==group)&(h==flag)
              for group in ['G1','G2','G3'] for flag in [True,False]}
    for sl,take in {**slices,**groups}.items():
        for k in [C,S,AC]:
            values = z['w'+k][take].mean(0)*100
            weights.append(dict(seed=seed,slice=sl,model=k,rows=int(take.sum()),
                                **dict(zip([*gate.EXPERTS[:-1],H],values))))
    for rate,n in REPS.items():
        print(seed,'mask',rate)
        for i in range(n):
            drop = info['masked'][str(rate)][i]
            mask = np.isin(drug,drop)
            assert len(drop)==round(rate*len(info['annotated'])/100)
            assert set(drop)<=set(info['annotated'])
            for k in BASE+[AC]:
                if rate==0 or k==H:
                    values = np.column_stack((abl['All',k][-1][:,:3],abl['G3',k][-1][:,0]))
                else:
                    v = w[:1] if k==U else w
                    p = np.where(mask[:,None],z['masked_'+k],z[k])
                    values = np.column_stack((metrics(y,p,ix,v),extra(y[g3],p[g3],ix[g3],v)[:,1]))
                stress.setdefault((rate,k,i),[]).append(values)
    return info


def summarize(abl,stress):
    def result(x,names,sd=None):
        row = {}
        for j,m in enumerate(names):
            row[m] = x[0,j]
            if len(x)>1:
                row[m+'_low'],row[m+'_high'] = np.percentile(x[1:,j],[2.5,97.5])
            if sd is not None:
                row[m+'_repeat_sd'] = sd[j]
        return row
    table,masking,raw = [],[],[]
    for sl,k in abl:
        refs = {C:[S,P],AC:[S,P],D:[N],AD:[N]}.get(k,[])
        for ref in ['']+refs:
            scores = np.mean(abl[sl,k],0)
            if ref:
                scores -= np.mean(abl[sl,ref],0)
            table.append(dict(slice=sl,model=k,reference=ref,**result(scores,AB)))
        for s,x in zip(SEEDS,abl[sl,k]):
            raw.append(dict(seed=s,slice=sl,model=k,**result(x[:1],AB)))
    for rate,n in REPS.items():
        for k in BASE+[AC]:
            for ref in (['',S,P] if k in (C,AC) else ['']):
                repeats = []
                for i in range(n):
                    scores = np.stack(stress[rate,k,i])
                    if ref:
                        scores -= np.stack(stress[rate,ref,i])
                    repeats.append(scores.mean(0))
                    for s,x in zip(SEEDS,scores):
                        raw.append(dict(seed=s,rate=rate,repeat=i,model=k,reference=ref,**result(x[:1],MS)))
                avg = np.mean(repeats,0)
                sd = np.std(np.asarray(repeats)[:,0],0,ddof=1) if n>1 else None
                baseline = np.mean(stress[0,k,0],0)[0]
                decay = {} if ref else dict(zip([m+'_drop' for m in MS],baseline-avg[0]))
                masking.append(dict(rate=rate,repeats=n,model=k,reference=ref,
                                    **result(avg,MS,sd),**decay))
    return pd.DataFrame(table),pd.DataFrame(masking),raw


def check(abl,stress):
    for k,expected in [(H,[62.71,67.88]),(P,[72.74,78.62]),(AC,[74.82,81.53]),(AD,[73.93,80.67])]:
        x = np.mean(abl['All',k],0)[0,:2]
        np.testing.assert_allclose(x/100,np.array(expected)/100,rtol=0,atol=1e-4)
    for k,cond,model,values in [(AC,'target',a.META,abl['All',AC]),
                                (AC,'no_mechanism',a.FROZEN,stress[100,AC,0])]:
        ref = pd.read_csv(a.OUT/'comparison.csv')
        for seed,x in zip(SEEDS,values):
            rows = ref[(ref.scope==f'seed-{seed}')&(ref.panel=='full')&(ref.subset=='all')&
                       (ref.condition==cond)&(ref.model==model)]
            for j,m in enumerate(AB[:2]):
                expected, = rows.loc[rows.metric==m,'point'].unique()
                np.testing.assert_allclose(x[0,j],expected*100,atol=1e-4,rtol=0)
    assert abs(np.mean(stress[100,AC,0],0)[0,0]-68.89)<.02
    print('Archive assertions passed')


def report(table,masking,weights):
    lines = ['# DB86 门控消融与测试端靶点缺失','',
             'Context-Gated 与 Static-Global 均按内层冷药分组做五折 CV，以 OOF Macro-F1 选择 L2 后全量重拟合。Archived-4CV 是原四折归档参数。P10 使用原固定回退。HDN 不参与四路非参数门控。',
             '分数和有效权重为百分比，差值为百分点。reference 非空时表示 model 减 reference。按种子等权平均。区间采用 1000 次共享冷药簇 Exp(1) 加权的 95% 分位区间，条件于已拟合模型与已抽取的掩盖名单，未校正多重比较。',
             '尾类按外层训练频次不超过 Q25 定义，按切片内观测尾类计算召回和 F1，保留其他类别的误报。无观测尾类时留空。',
             '仅删除测试冷药的全部靶点，已知药物图保持不变。30% 和 50% 各重复 5 次，按重复平均指标和配对差值。SD 为五次三种子均值的样本标准差。drop 为零掩盖减当前值。','']
    def block(title,df,cols):
        lines.extend(['## '+title,'','|'+'|'.join(cols)+'|','|'+'---|'*len(cols)])
        for row in df[cols].itertuples(index=False,name=None):
            lines.append('|'+'|'.join('' if pd.isna(x) else f'{x:.2f}' if isinstance(x,float) else str(x)
                                      for x in row)+'|')
        lines.append('')
    block('全测试集',table[(table.slice=='All')&(table.reference=='')],['model',*AB])
    block('五折配对差值',table[(table.reference!='')&table.model.isin([C,D])],
          ['slice','model','reference','macro_f1','macro_f1_low','macro_f1_high','macro_ap','macro_ap_low','macro_ap_high'])
    block('有效专家权重',weights[(weights.seed=='mean')&weights.slice.str.contains('has_target')],
          ['slice','model',*gate.EXPERTS[:-1],H])
    block('冻结压力测试',masking[masking.reference==''],['rate','model',*MS,'macro_f1_drop','macro_f1_repeat_sd'])
    block('冻结配对差值',masking[masking.reference!=''],['rate','model','reference','macro_f1',
          'macro_f1_low','macro_f1_high','macro_f1_repeat_sd','macro_ap','macro_ap_low','macro_ap_high'])
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf8')


def run():
    ids = sorted(set().union(*[set(a.read_json(a.outer.frozen_split(s))['held_out_drug_ids']) for s in SEEDS]))
    shared = np.vstack((np.ones(len(ids)),np.random.default_rng([4078,0]).exponential(size=(1000,len(ids)))))
    abl,stress,weights = {},{},[]
    audit = {s:score_seed(s,ids,shared,abl,stress,weights) for s in SEEDS}
    check(abl,stress)
    table,masking,raw = summarize(abl,stress)
    df = pd.DataFrame(weights)
    means = df.drop(columns='seed').groupby(['slice','model'],as_index=False).mean()
    means['seed'] = 'mean'
    df = pd.concat([means,df],ignore_index=True)
    np.testing.assert_allclose(df[[*gate.EXPERTS[:-1],H]].sum(axis=1),100,atol=1e-8)
    packet = dict(seeds=SEEDS,audit=audit,bootstrap=dict(draws=1000,rng=[4078,0],unit='cold drug'),
                  mask_rng='[3107, seed, rate, repeat]',units='percent and percentage points',
                  per_seed=raw)
    for label,data in [('gating_ablation',table),('expert_weights_by_slice',df),('target_masking',masking)]:
        data.to_csv(OUT/(label+'.csv'),index=False)
        packet[label] = data.to_dict('records')
    (OUT/'results.json').write_text(json.dumps(packet,indent=2,default=lambda x:x.item()).replace('NaN','null'),encoding='utf8')
    report(table,masking,df)
    print('All assertions passed',OUT)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):
        if '--from-cache' not in sys.argv:
            prepare()
        run()

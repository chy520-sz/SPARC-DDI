"""Stage 9. Read-only paired analysis of frozen DrugBank predictions and networks."""
import argparse, json, math, subprocess, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats as st
from sklearn.metrics import average_precision_score, f1_score
import run_v2_stage8_analysis as a
from run_v2_stage8_analysis import stage6, stage7, stage5d, b12, read, SEEDS, EVENTS

OUT = a.OUTPUT.with_name('stage9_interpretability_stats')
ROOT = OUT.parents[1]
TAB, FIG = OUT/'tables', OUT/'figures'
for folder in (TAB,FIG):
    folder.mkdir(exist_ok=True,parents=True)
MODELS = ('SA-DDI','RISE-DDI','HDN-50',*a.MODELS)
PAIRS = [('Sigmoid',k) for k in MODELS[:-1]]+[(k,'Baseline') for k in 'ABC']+[('BC',k) for k in 'ABC']
GAME = ('Baseline','A','B','AB','C','AC','BC','Sigmoid')
MET = ('AP','F1','Acc','ECE15')

def save(name,obj):
    (OUT/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,
        default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item(),indent=1),encoding='utf8')

def csv(name,rows):
    pd.DataFrame(rows).to_csv(TAB/(name+'.csv'),index=False,encoding='utf-8-sig')

def sources(seed):
    tag=f'seed-{seed}'
    frozen=ROOT/'frozen-three-seeds'/tag
    audit=ROOT/'paper-rebuttal-audit/cross_backbone'
    sa=next(x for x in read(audit/'results.json')['per_seed'] if x['model']=='SA-DDI'
            and x['seed']==seed and x['slice']=='All')
    yield 'SA-DDI',audit/'sa_ddi'/tag/'outer/test-scores.npz','p',dict(AUPR=sa['macro_ap']/100,F1=sa['macro_f1']/100)
    rise=frozen/'rise-b1'
    yield 'RISE-DDI',rise/'test-scores.npz','RISE-B1',read(rise/'metrics.json')['metrics']['RISE-B1']
    hdn,=(frozen/'hdn').glob(f'run-*/{tag}/test-scores.npz')
    yield 'HDN-50',hdn,'p',read(hdn.parent/'metrics.json')['test']
    report=read(stage6.OUTPUT/'summary.json')['per_seed'][str(seed)]
    for k in a.MODELS[:-1]:
        f=stage6.OUTPUT/'scores'/k/tag/'test-scores.npz'
        assert a.sha(f)==report['scores'][k]['sha256']
        yield k,f,'p',report['models'][k]['All']
    z=read(stage7.OUTPUT/'summary.json')['per_seed'][str(seed)]['sigmoid']
    f=stage7.OUTPUT/'zero-train'/tag/'sigmoid-test-scores.npz'
    assert a.sha(f)==z['export']['sha256']
    yield 'Sigmoid',f,'p',z['arm']['All']

def aligned(path,key,test):
    with np.load(path) as f:
        idx=pd.Index(f['row'])
        loc=idx.get_indexer(test.index)
        assert idx.is_unique and test.index.is_unique and len(loc)==len(idx) and min(loc)>=0
        np.testing.assert_array_equal(f['y'][loc],test.Y)
        p=f[key][loc].astype(float)
        assert p.shape==(len(test),86) and p.min()>=0
        np.testing.assert_allclose(p.sum(1),1,atol=2e-6)
    return p,int((loc!=np.arange(len(loc))).sum())

def byclass(y,p):
    classes=np.unique(y)
    return np.stack((np.atleast_1d(average_precision_score(y[:,None]==classes,p[:,classes],average=None)),
        f1_score(y,p.argmax(1),labels=classes,average=None,zero_division=0)))

def bootstrap(y,p,d,w):
    # Only positive thresholds change recall. Assign tied scores to a single prefix.
    D=w.shape[1]
    count=np.empty((3,len(y),D),np.float32)
    ends=[]
    start=0
    for c in EVENTS:
        pos=y==c
        thresholds=-np.unique(p[pos,c])[::-1]
        bucket=np.searchsorted(thresholds,-p[:,c])
        idx=bucket*D+d
        end=start+len(thresholds)
        for j,ii in enumerate([idx,idx[pos]]):
            b=np.bincount(ii,minlength=(len(thresholds)+1)*D).reshape(-1,D)[:-1]
            count[j,start:end]=b.cumsum(0)
        count[2,start:end]=b
        ends.append(end-1)
        start=end
    # Products accumulate integer counts exactly in FP32 (TF32 disabled).
    mat=torch.as_tensor(count[:,:start],device='cuda').transpose(1,2)
    den=torch.as_tensor(np.repeat(ends,np.diff([-1]+ends)),device='cuda')
    assert w.max()*len(y)<2**24
    aps=[]
    for chunk in torch.as_tensor(w,device='cuda',dtype=torch.float32).split(64):
        n,tp,inc=(chunk@mat).double()
        aps.append(((tp/n.clamp_min(1))*inc/tp[:,den].clamp_min(1)).sum(1)/86)
    ap=torch.cat(aps).cpu().numpy()
    pred=p.argmax(1)
    good=pred==y
    def agg(x,k=86,wt=None):
        return np.bincount(d*k+x,weights=wt,minlength=k*D).reshape(D,k)
    actual=w@agg(y)
    calls=w@agg(pred)
    hit=w@agg(y,wt=good.astype(float))
    total=actual.sum(1)
    f=(2*hit/np.maximum(actual+calls,1)).mean(1)
    conf=p.max(1)
    ece=abs(w@agg(np.minimum((15*conf).astype(int),14),15,conf-good)).sum(1)/total
    return np.column_stack((ap,f,hit.sum(1)/total,ece))

def shapley(seed,scores):
    out=[]
    for group in ('All','Tail','G3','Missing'):
        for j,metric in enumerate(MET[:2]):
            v=np.array([scores[k][group][j] for k in GAME])
            ph={}
            for i,key in zip((1,2,4),'ABC'):
                ph[key]=sum((v[m+i]-v[m])*(1/6 if m.bit_count()==1 else 1/3)
                            for m in range(8) if not m&i)
            err=abs(sum(ph.values())-(v[7]-v[0]))
            assert err<1e-12
            for i,jj,key in [(1,2,'AB'),(1,4,'AC'),(2,4,'BC')]:
                ph[key]=np.mean([v[m+i+jj]-v[m+i]-v[m+jj]+v[m] for m in (0,7-i-jj)])
            out.append(dict(seed=seed,slice=group,metric=metric,**ph,gain=v[7]-v[0],error=err))
    return out

def stats_run():
    rows,col,split,_=a.data()
    state=a.LockedOuterInputs(rows,col)
    targets,_=stage6.raw_targets()
    rng=np.random.default_rng(2026)
    audit,sh,cls,correct,boot=[],[],[],[],[]
    for seed in SEEDS:
        outer=a.locked_split(rows,split,seed)
        train,_,test=outer[0]
        ref=stage5d.references(seed,outer,state.fps,state.sizes)
        frame=ref['frame']
        y=test.Y.to_numpy()
        _,d=np.unique(frame.drug,return_inverse=True)
        D=d.max()+1
        w=np.vstack((np.ones(D),rng.multinomial(D,np.ones(D)/D,2000)))
        masks=dict(G3=frame.group.eq('G3').to_numpy(),Missing=~frame.drug.map(lambda x:bool(targets.get(x))).to_numpy())
        scores={}
        cs,ok,bs=[],[],[]
        for k,path,key,expected in sources(seed):
            print(seed,k,flush=True)
            p,moved=aligned(path,key,test)
            c=byclass(y,p)
            assert c.shape==(2,86)
            err=max(abs(c.mean(1)-[expected['AUPR'],expected['F1']]))
            assert err<1e-6,(path,err)
            b=bootstrap(y,p,d,w)
            np.testing.assert_allclose(b[0,:2],c.mean(1),atol=1e-12,rtol=0)
            if k=='Baseline':
                check=average_precision_score(y[:,None]==EVENTS,p,sample_weight=w[1,d])
                np.testing.assert_allclose(check,b[1,0],atol=1e-12,rtol=0)
            audit.append(dict(seed=seed,model=k,n=len(y),drugs=D,reordered=moved,error=err,
                              sha256=a.sha(path),**dict(zip(MET,b[0]))))
            if k in GAME:
                scores[k]=dict(All=c.mean(1),Tail=c[:,ref['classes']['Tail']].mean(1),
                    **{g:byclass(y[m],p[m]).mean(1) for g,m in masks.items()})
            cs.append(c)
            ok.append(p.argmax(1)==y)
            bs.append(b)
        sh.extend(shapley(seed,scores))
        cls.append(cs)
        correct.append(ok)
        boot.append(bs)
        csv('archive_audit',audit)
    tests(np.array(cls).mean(0),np.concatenate(correct,axis=1),np.array(boot),audit,sh)


def tests(cls,correct,boot,audit,sh):
    ci,rank,mc,tt,fr=[],[],[],[],[]
    mean=boot.mean(0)
    for u,v in PAIRS:
        i,j=map(MODELS.index,(u,v))
        pair=dict(model=u,reference=v)
        for h,name in enumerate(MET):
            delta=(mean[i]-mean[j])[:,h]
            d=delta[1:]
            lo,hi=np.quantile(d,[.025,.975])
            pv=min(1,2*(1+min(sum(d<=0),sum(d>=0)))/(len(d)+1))
            ci.append(dict(**pair,metric=name,delta=delta[0],lo=lo,hi=hi,p=pv))
            z=boot[:,i,0,h]-boot[:,j,0,h]
            t,p=st.ttest_1samp(z,0)
            tt.append(dict(**pair,metric=name,t=t,p=p,g_z=z.mean()/z.std(ddof=1)/math.sqrt(math.pi)))
            if h<2:
                x=cls[i,h]-cls[j,h]
                r=st.rankdata(abs(x[x!=0]))
                rank.append(dict(**pair,metric=name,p=st.wilcoxon(x).pvalue,
                    r=r@np.sign(x[x!=0])/r.sum(),dz=x.mean()/x.std(ddof=1)))
        n01=int(sum(correct[i]&~correct[j]))
        n10=int(sum(~correct[i]&correct[j]))
        stat=max(0,abs(n01-n10)-1)**2/(n01+n10)
        mc.append(dict(**pair,n01=n01,n10=n10,chi2=stat,p=st.chi2.sf(stat,1),
            exact_p=st.binomtest(n01,n01+n10).pvalue,OR=n01/n10))
    for h,name in enumerate(MET[:2]):
        fam=[x for x in rank if x['metric']==name]
        for x,q in zip(fam,st.false_discovery_control([x['p'] for x in fam])):
            x['q']=q
        x=cls[:,h]
        chi,p=st.friedmanchisquare(*x)
        cd=st.studentized_range.ppf(.95,12,np.inf)*math.sqrt(12*13/(12*86))
        fr.append(dict(metric=name,chi2=chi,p=p,CD=cd,ranks=dict(zip(MODELS,st.rankdata(-x,axis=0).mean(1)))))
    out=dict(audit=audit,shapley=sh,bootstrap=ci,wilcoxon=rank,mcnemar=mc,paired_t=tt,friedman=fr)
    for key,records in out.items():
        csv(key,records)
    save('statistics',out)


def dist(x):
    q1,med,q3=np.quantile(x,[.25,.5,.75])
    return dict(n=len(x),mean=np.mean(x),median=med,q1=q1,q3=q3,iqr=q3-q1,std=np.std(x,ddof=1))

class Probe:
    def __init__(self,seed,rows,col,split,state):
        self.seed,self.col,self.state=seed,col,state
        outer=a.locked_split(rows,split,seed)
        self.train,_,self.test=outer[0]
        ref=stage5d.references(seed,outer,state.fps,state.sizes)
        self.frame=ref['frame'].reset_index(drop=True)
        self.prior,self.gate,proof=a.calibrations(seed,outer,read(stage7.OUTPUT/'summary.json'))
        self.p,self.ctx=a.build_probs(seed,outer,ref,state.fps,self.prior,self.gate)
        np.testing.assert_allclose(self.p['Sigmoid'],a.archive_scores(Path(proof['path']),self.test,proof['sha256']),atol=1e-14,rtol=0)
        self.assets=state.archived_assets(seed,self.train)
        self.targets=state.target_profiles
        folder=b12.folder_for('b12',seed)
        self.bio=a.checkpoint_model(folder,seed,self.assets)
        self.base=a.checkpoint_model(b12.folder_for('baseline',seed),seed)
        self.head=self.frame.cold_role.eq('head').to_numpy()
        self.names=self.frame.drug.to_numpy()
        self.ids=[self.test[k].map(col.drug_indices).to_numpy() for k in ('ID1','ID2')]
        self.y=self.test.Y.to_numpy()
        self.idx=self.test.index.to_numpy()
        with np.load(folder/'target-transform.npz') as z:
            self.vocab=z['vocabulary'].tolist()
            self.idf,self.components=z['idf'],z['components']
        self.level=(b12.GATE_LIMIT*self.bio.bio_gate.tanh()).cpu().numpy()
        self.cache={}
        self.frags={}
        self.projections={}

    def graph(self,idx):
        ids=[v[idx] for v in self.ids]
        h,t,g=self.col.indexed(*ids)
        h.drug_index,t.drug_index=map(torch.as_tensor,ids)
        return h,t,g

    def intrinsic(self):
        print('Gates',self.seed,flush=True)
        conf=[]
        def capture(module,inputs,value):
            conf.append(value.sigmoid().squeeze(-1).cpu().numpy())
        hook=self.bio.confidence.register_forward_hook(capture)
        cold=[]
        errors=[]
        for j in range(0,len(self.y),512):
            ix=np.arange(j,min(j+512,len(self.y)))
            h,t,g=[x.cuda() for x in self.graph(ix)]
            for k,model in [('Baseline',self.base),('B',self.bio)]:
                z=model.KGE.score_all(*model.encode(h.clone(),t.clone(),g))
                errors.append(np.abs(a.softmax(z.cpu().numpy().astype(float),axis=1)-self.p[k][ix]).max())
            cold.append(conf.pop()[np.arange(len(ix))+(~self.head[ix])*len(ix)])
        hook.remove()
        print('Max replay error',max(errors),flush=True)
        assert max(errors)<.001
        values=pd.DataFrame(np.concatenate(cold)).groupby(self.names).mean()
        drugs=[]
        for d,x in values.iterrows():
            drugs.append(dict(seed=self.seed,drug=d,annotated=bool(self.targets.get(d)),
                usable=bool(self.bio.target_available[self.col.drug_indices[d]]),confidence=x.mean(),
                **{f'depth{j}':u for j,u in enumerate(x)}))
        path=[self.p['Baseline'],self.p['B'],self.ctx['param'],self.p['Sigmoid']]
        pt=np.stack([v[np.arange(len(self.y)),self.y] for v in path],axis=1)
        parts=np.diff(pt,axis=1,prepend=0.)
        flag=self.frame.drug.map(lambda d:bool(self.targets.get(d))).to_numpy()
        dec=[]
        for g in ('All','G1','G2','G3'):
            for label,sel in [('Annotated',flag),('Missing',~flag)]:
                mask=sel if g=='All' else sel & self.frame.group.eq(g).to_numpy()
                x=parts[mask].mean(0)
                dec.append(dict(seed=self.seed,group=g,target=label,**dict(zip(['Baseline','B','C','A'],x)),
                    final=x.sum(),**{f'share_{k}':v/x.sum() for k,v in zip(['Baseline','B','C','A'],x)},
                    **dist(self.ctx['gate_weight'][mask])))
        return drugs,dec,dict(seed=self.seed,depths=self.level,replay_max=max(errors),prior=self.prior,gate=self.gate)

    def fragments(self,d):
        if d not in self.frags:
            col=self.col
            i=col.drug_indices[d]
            e=col.edge_offset[i]
            src,dst=col.edges[:,e:e+col.edge_count[i]]
            s=col.node_offset[i]
            y=col.node_types[s:s+col.node_count[i]]
            mapping={int(f):src[(dst==f)&(y[src]==0)].tolist() for f in np.where(y==1)[0]}
            assert len(mapping)==col.fragment_count[i]  # memberships can overlap
            self.frags[d]=mapping
        return self.frags[d]

    def project(self,d,removed):
        if (d,removed) not in self.projections:
            remain=self.targets.get(d,set())-set(removed)
            m=b12.target_matrix([d],{d:remain},self.vocab)
            z=np.asarray(m.multiply(self.idf).tocsr()@self.components.T,dtype=np.float32)[0]
            n=np.linalg.norm(z)
            z=z*(math.sqrt(128)/max(n,1e-8) if n>1e-8 else 0)
            self.projections[d,removed]=(z,n>1e-8)
        return self.projections[d,removed]

    def evaluate(self,requests):
        todo=list(dict.fromkeys(x for x in requests if x not in self.cache))
        print('Read-only perturbations',len(todo),flush=True)
        for start in range(0,len(todo),384):
            batch=todo[start:start+384]
            ix=np.array([x[0] for x in batch])
            h,t,g=self.graph(ix)
            positions=np.arange(len(ix))+(~self.head[ix])*len(ix)
            ids=torch.cat((h.drug_index,t.drug_index)).cuda()
            true,visible=self.bio.target[ids],self.bio.target_available[ids]
            offsets=[]
            for v in self.ids:
                n=self.col.node_count[v[ix]]
                offsets.append(n.cumsum()-n)
            override=[]
            for j,(i,masked,removed) in enumerate(batch):
                d=self.names[i]
                side=int(not self.head[i])
                for f in masked:
                    nodes=np.asarray([f])+offsets[side][j]
                    (h,t)[side].x[nodes]=0
                if removed:
                    override.append((positions[j],*self.project(d,removed)))
            if override:
                loc,z,vis=zip(*override)
                true[list(loc)]=torch.as_tensor(np.stack(z),device='cuda',dtype=true.dtype)
                visible[list(loc)]=torch.as_tensor(np.array(vis,dtype=bool),device='cuda')
            h,t,g=[v.cuda() for v in (h,t,g)]
            base=self.base.KGE.score_all(*self.base.encode(h.clone(),t.clone(),g))
            # Replicate the frozen evaluation branch, substituting only per-example targets.
            m=self.bio
            raw=torch.stack(m.separate_messages(h,t,g)[0],1)
            chem=m.chem(m.morgan[ids])
            pred=m.bio_predict(torch.cat((raw,chem[:,None].expand_as(raw)),dim=-1))
            confidence=m.confidence(torch.cat((raw,pred,visible[:,None,None].expand(-1,6,1).float()),-1)).sigmoid()
            signal=torch.where(visible[:,None,None],true[:,None],pred)
            H,T=(raw+b12.GATE_LIMIT*m.bio_gate.tanh()[None,:,None]*confidence*signal).chunk(2)
            b=m.KGE.score_all(H,T,m.co_attention(H,T))
            p0,pb=[a.softmax(v.cpu().numpy().astype(float),axis=1) for v in (base,b)]
            param=stage6.role_probability(pb,self.ctx['counts'][ix],self.prior)
            ours,_=stage7.sigmoid_fuse(param,*(self.ctx[k][ix] for k in ('vote','active','smax')),self.gate)
            for j,key in enumerate(batch):
                y=self.y[key[0]]
                self.cache[key]=np.array([p0[j,y],ours[j,y],pb[j,y]])

    def attention(self,i):
        out={}
        for key,model in [('Baseline',self.base),('B',self.bio)]:
            events=[]
            def pre(module,args,kwargs):
                return args,dict(kwargs,return_attention_weights=True)
            def collect(module,args,value):
                result,(edges,weights)=value
                events.append(dict(block=len(events)//2,direction=['H>T','T>H'][len(events)%2],
                                   edges=edges.T.cpu().numpy(),weights=weights.cpu().numpy()))
                return result
            hooks=[]
            for block in model.blocks:
                gat=block.interAtt.inter
                hooks.extend([gat.register_forward_pre_hook(pre,with_kwargs=True),gat.register_forward_hook(collect)])
            h,t,g=[v.cuda() for v in self.graph(np.array([i]))]
            H,T,alpha=model.encode(h,t,g)
            for hook in hooks:
                hook.remove()
            assert len(events)==12
            mat=alpha[0].cpu().numpy().reshape(6,6)
            out[key]=dict(coattention=mat,peak_abs=np.unravel_index(abs(mat).argmax(),mat.shape),brics=events)
        return out

@torch.inference_mode()
def intrinsic_run():
    rows,col,split,_=a.data()
    state=a.LockedOuterInputs(rows,col)
    drugs,dec,gates=[],[],[]
    for seed in SEEDS:
        q=Probe(seed,rows,col,split,state)
        x,y,z=q.intrinsic()
        drugs.extend(x)
        dec.extend(y)
        gates.append(z)
        del q
    comparison=[]
    df=pd.DataFrame(drugs)
    for seed in (*SEEDS,'pooled'):
        sel=df if seed=='pooled' else df[df.seed==seed]
        x,y=[sel[sel.annotated==b].confidence.to_numpy() for b in (True,False)]
        u,p=st.mannwhitneyu(x,y,alternative='two-sided')
        comparison.append(dict(seed=seed,annotated=dist(x),missing=dist(y),U=u,p=p,cliff=2*u/len(x)/len(y)-1))
    depth=np.array([z['depths'] for z in gates])
    level=[dict(layer=i,mean=x.mean(),sd=x.std(ddof=1),**dict(zip(map(str,SEEDS),x))) for i,x in enumerate(depth.T)]
    out=dict(drugs=drugs,decomposition=dec,gates=gates,confidence_tests=comparison,depth=level)
    for k,v in out.items():
        csv(k,v)
    save('intrinsic',out)


def evidence(q,i,known,bank):
    r=q.frame.iloc[i]
    ids,probs=bank[r.partner,r.cold_role]
    sim=np.array(a.DataStructs.BulkTanimotoSimilarity(q.state.fps[r.drug],[q.state.fps[known[j]] for j in ids]))
    weights=stage6.top_weights(sim[None])[0]
    order=[int(j) for j in np.argsort(-weights,kind='stable') if weights[j]>0]
    y=q.y[i]
    param=q.ctx['param'][i,y]
    def predict(removed):
        s=sim.copy()
        s[list(removed)]=0
        lo,hi,center,slope=q.gate
        w=lo+(hi-lo)*a.expit(slope*(s.max()-center)) if s.max()>0 else 0
        return (1-w)*param+w*(stage6.top_weights(s[None])[0]@probs[:,y])
    assert abs(predict([])-q.p['Sigmoid'][i,y])<1e-12
    return order,predict,[dict(drug=known[ids[j]],similarity=sim[j],weight=weights[j],
                              true_class_vote=probs[j,y]) for j in order]

def probe_key(i,kind,x):
    return (i,(),tuple(sorted(x))) if kind=='Target' else (i,tuple(sorted(x)),())

@torch.inference_mode()
def faith_run():
    rows,col,split,_=a.data()
    q=Probe(42,rows,col,split,a.LockedOuterInputs(rows,col))
    rng=np.random.default_rng(42)
    known=sorted(stage6.drug_ids(q.train))
    bank=stage6.partner_index(q.train,known)
    cases=read(a.OUTPUT/'cases/case_studies.json')['cases']
    examples=[q.test.index.get_loc(c['row']) for c in cases]
    sample=[]
    eligible={}
    vocab=set(q.vocab)
    ids={d:sorted(q.targets.get(d,set()) & vocab) for d in np.unique(q.names)}
    for g in ('G1','G2','G3'):
        candidates=[i for i in np.flatnonzero(q.frame.group.eq(g)) if len(ids[q.names[i]])>=2
           and col.fragment_count[col.drug_indices[q.names[i]]]>=2 and q.ctx['active'][i]
           and len(bank[q.frame.partner.iloc[i],q.frame.cold_role.iloc[i]][0])>=5]
        eligible[g]=len(candidates)
        selected=[]
        for i in rng.permutation(candidates):
            if len(evidence(q,i,known,bank)[0])>=5:
                selected.append(i)
            if len(selected)==80:
                break
        assert len(selected)==80,(g,len(selected))
        sample.extend(selected)
    print('Eligible',eligible,flush=True)
    allrows=list(dict.fromkeys(examples+sample))
    singles=[]
    for i in allrows:
        d=q.names[i]
        singles.append((i,(),()))
        for f in q.fragments(d):
            singles.append((i,(f,),()))
        for target in sorted(q.targets.get(d,set())):
            singles.append((i,(),(target,)))
        np.testing.assert_allclose(q.project(d,())[0],q.bio.target[col.drug_indices[d]].cpu().numpy(),atol=1e-5)
    q.evaluate(singles)
    loto,brics,details=[],[],[]
    errors=[]
    for i in allrows:
        d=q.names[i]
        full=q.cache[i,(),()]
        errors.append(max(abs(full[j]-q.p[m][i,q.y[i]]) for j,m in enumerate(('Baseline','Sigmoid','B'))))
        item=dict(row=q.idx[i],drug=d,group=q.frame.group.iloc[i],event=q.y[i]+1)
        for f,atoms in q.fragments(d).items():
            delta=full-q.cache[i,(f,),()]
            brics.append(dict(**item,node=f,atoms=atoms,Baseline=delta[0],Ours=delta[1]))
        for t in sorted(q.targets.get(d,set())):
            delta=full-q.cache[i,(),(t,)]
            loto.append(dict(**item,target=t,in_vocabulary=t in vocab,B=delta[2],Ours=delta[1]))
    assert max(errors)<.001,max(errors)
    cache=pickle.loads(a.GRAPH_CACHE.read_bytes())
    for i,c in zip(examples,cases):
        d=q.names[i]
        details.append(dict(case=c['case'],row=q.idx[i],drug=d,smiles=cache[d][0],pair=c['drug_u_name']+' → '+c['drug_v_name'],
            attention=q.attention(i),brics=[x for x in brics if x['row']==q.idx[i]],
            targets=[x for x in loto if x['row']==q.idx[i]]))
    csv('brics',brics)
    csv('loto',sorted(loto,key=lambda x:-x['Ours']))
    save('case_attention',details)
    req,plans,neighbors=[],[],[]
    for i in sample:
        d=q.names[i]
        for method in ('Baseline','Ours','Target','Retrieval'):
            if method=='Retrieval':
                order,fun,info=evidence(q,i,known,bank)
                neighbors.append(dict(row=q.idx[i],contributors=info))
            else:
                keys=ids[d] if method=='Target' else list(q.fragments(d))
                j=int(method!='Baseline')
                order=sorted(keys,key=lambda x:q.cache[probe_key(i,method,[x])][j])
            frac=method in ('Baseline','Ours')
            grid=[0,.10,.25,.5,.75,1.] if frac else list(range(6))
            sizes=[min(len(order),math.ceil(v*len(order)) if frac else v) for v in grid]
            keep=math.ceil(len(order)/2) if frac else 1
            runs=[]
            for rank in [order]+[rng.permutation(order).tolist() for _ in range(5)]:
                subsets=[rank[:n] for n in sizes]+[rank[keep:]]
                if method=='Retrieval':
                    # Sufficiency retains only the top contributor, without bank refill.
                    vals=[fun(x) for x in subsets[:-1]]
                    vals.append(fun(set(range(len(bank[q.frame.partner.iloc[i],q.frame.cold_role.iloc[i]][0])))-{rank[0]}))
                else:
                    vals=[probe_key(i,method,x) for x in subsets]
                    req.extend(vals)
                runs.append(vals)
            plans.append((i,method,grid,sizes,runs))
    q.evaluate(req)
    raw=[]
    for i,method,grid,sizes,runs in plans:
        y=np.array(runs if method=='Retrieval' else [[q.cache[x][int(method!='Baseline')] for x in run] for run in runs])
        ordered,random=y[0,:-1],y[1:,:-1].mean(0)
        full=ordered[0]
        auc=np.trapezoid(random-ordered,np.array(grid)/grid[-1])
        raw.append(dict(row=q.idx[i],drug=q.names[i],group=q.frame.group.iloc[i],method=method,
            grid=grid,sizes=sizes,ordered=ordered,random=random,full=full,auc=auc,
            suff_gap=full-y[0,-1],random_suff_gap=full-y[1:,-1].mean(),random_repeats=y[1:]))
    results=[]
    for method in ('Baseline','Ours','Target','Retrieval'):
        data=[x for x in raw if x['method']==method]
        df=pd.DataFrame(data)
        pooled=df.groupby('drug')[['auc','suff_gap','random_suff_gap']].mean()
        x=pooled.auc
        summary=dict(method=method,n=len(data),drugs=len(x),grid=data[0]['grid'],auc=df.auc.mean(),
            p=st.wilcoxon(x).pvalue,suff_gap=df.suff_gap.mean(),random_suff_gap=df.random_suff_gap.mean(),
            suff_p=st.wilcoxon(pooled.suff_gap,pooled.random_suff_gap).pvalue)
        for k in ('ordered','random','sizes'):
            summary[k]=np.mean(df[k].tolist(),axis=0)
        print(summary,flush=True)
        results.append(summary)
    csv('faithfulness',results)
    csv('deletion_by_pair',raw)
    save('faith',dict(eligible_before_positive_weights=eligible,max_replay_error=max(errors),cases=details,
        brics=brics,loto=loto,neighbors=neighbors,rows=raw,curves=results))



INK,TEAL,ORANGE,GOLD,BLUE,GRAY='#1B4F66','#2A9D8F','#E76F51','#E9C46A','#457B9D','#7F8C8D'
LABEL=dict(zip(MODELS,['SA-DDI','RISE-DDI','HDN 50轮','Baseline','+A','+B','+C','+A+B','+A+C','+B+C','初步 Ours','Unified Ours']))

def title(ax,s,axis='y'):
    ax.set_title(s,loc='left',pad=15,color=INK,fontsize=13)
    ax.set_axisbelow(True)
    ax.grid(axis=axis,ls='--',lw=.6,color='#D8E0E4')

def fig9(plt,r):
    fig,(ax,b,c)=plt.subplots(1,3,figsize=(16,5.3),width_ratios=[1,1,1.5])
    fig.subplots_adjust(left=.055,right=.985,top=.83,bottom=.22,wspace=.3)
    z=np.array([x['depths'] for x in r['gates']])
    ax.bar(range(6),z.mean(0),yerr=z.std(0,ddof=1),color=BLUE,capsize=4,alpha=.85)
    for j,v in enumerate(z):
        ax.scatter(np.arange(6)+(j-1)*.13,v,s=28,color=[INK,TEAL,ORANGE][j],label=str(SEEDS[j]),zorder=4)
    ax.axhline(0,color=GRAY,lw=.8)
    ax.set(xlabel='交互层索引',ylabel='有符号注入系数',ylim=(-.39,.30))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,frameon=False,fontsize=9)
    title(ax,'(a)  深度门控 · 均值与标准差')
    x=r['unique_confidence']['values']
    for body,color in zip(b.violinplot(x,showextrema=False)['bodies'],[TEAL,ORANGE]):
        body.set_facecolor(color)
        body.set_alpha(.52)
    b.boxplot(x,widths=.13,showfliers=False,medianprops={'color':INK,'linewidth':2})
    b.set(ylim=(0,1.12),ylabel='冷药平均置信门控',xticks=[1,2],
          xticklabels=[f'{n}\n中位数 {np.median(v):.3f}' for n,v in zip(['有靶点','无靶点'],x)])
    b.text(.5,.95,'Mann–Whitney  p = %.2g'%r['unique_confidence']['p'],ha='center',transform=b.transAxes)
    title(b,'(b)  靶点可用性与置信门控')
    tab=pd.DataFrame(r['decomposition'])
    tab=tab[tab.group!='All'].groupby(['group','target']).mean(numeric_only=True)
    x=np.arange(6)
    for key,color,label in zip(['Baseline','B','C','A'],[INK,TEAL,GOLD,ORANGE],['Baseline','B 增量','C 增量','A 增量']):
        if key=='Baseline':
            pos,neg=np.zeros(6),np.zeros(6)
        v=tab[key].to_numpy()*100
        c.bar(x,v,bottom=np.where(v>=0,pos,neg),label=label,color=color,width=.7)
        pos+=np.maximum(v,0)
        neg+=np.minimum(v,0)
    c.scatter(x,tab.final*100,color='white',edgecolor='black',marker='D',label='最终值',zorder=5)
    c.axhline(0,color=GRAY,lw=.7)
    c.set(xticks=x,xticklabels=[g+'\n'+('有' if t=='Annotated' else '无') for g,t in tab.index],
          ylabel='真类概率及有符号增量（百分点）',ylim=(-14,102))
    c.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=5,frameon=False,fontsize=9,columnspacing=.9,handlelength=1)
    title(c,'(c)  真类概率分解 · 按相似度与靶点分层')
    return fig

def draw_mol(ax,case,key,cmap,norm):
    import re,xml.etree.ElementTree as ET
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch,Ellipse
    mol=Chem.MolFromSmiles(case['smiles'])
    groups={i:z['node'] for z in case['brics'] for i in z['atoms']}
    assert len(groups)==sum(len(z['atoms']) for z in case['brics'])==mol.GetNumAtoms()
    colors={i:cmap(norm(z[key]*100))[:3] for z in case['brics'] for i in z['atoms']}
    bonds={b.GetIdx():colors[b.GetBeginAtomIdx()] for b in mol.GetBonds()
           if groups[b.GetBeginAtomIdx()]==groups[b.GetEndAtomIdx()]}
    draw=rdMolDraw2D.MolDraw2DSVG(500,295)
    draw.drawOptions().useBWAtomPalette()
    draw.DrawMolecule(mol,highlightAtoms=list(colors),highlightAtomColors=colors,
                      highlightBonds=list(bonds),highlightBondColors=bonds)
    draw.FinishDrawing()
    # Translate RDKit SVG paths directly to vector patches, including glyph outlines.
    for elem in ET.fromstring(draw.GetDrawingText()):
        att=elem.attrib
        style=dict(x.split(':',1) for x in att.get('style','').split(';') if ':' in x)
        kw=dict(facecolor=style.get('fill',att.get('fill','black')),edgecolor=style.get('stroke','none'),
                linewidth=float(style.get('stroke-width','1').replace('px',''))*.52)
        if elem.tag.endswith('ellipse'):
            x,y,rx,ry=[float(att[k]) for k in ('cx','cy','rx','ry')]
            ax.add_patch(Ellipse((x,y),2*rx,2*ry,**kw))
        if elem.tag.endswith('path'):
            points,codes=[],[]
            for command,coords in re.findall(r'([A-Za-z])([^A-Za-z]*)',att['d']):
                if command=='Z':
                    points.append((0,0))
                    codes.append(MPath.CLOSEPOLY)
                    continue
                pts=np.fromstring(coords.replace(',',' '),sep=' ').reshape(-1,2)
                codes.extend([dict(M=1,L=2,Q=3,C=4)[command]]*len(pts))
                points.extend(pts)
            ax.add_patch(PathPatch(MPath(points,codes),**kw))
    ax.set(xlim=(0,500),ylim=(295,0),aspect='equal')
    ax.axis('off')

def fig10(plt,r):
    from matplotlib.colors import Normalize,LinearSegmentedColormap
    case=r['cases'][1]
    fig=plt.figure(figsize=(15,11))
    gs=fig.add_gridspec(3,3,left=.055,right=.98,top=.91,bottom=.09,wspace=.38,hspace=.60,width_ratios=[1,1,1.15])
    mats=[np.array(case['attention'][k]['coattention']) for k in ('Baseline','B')]
    limit=np.max(np.abs(mats))
    heat=[fig.add_subplot(gs[0,i]) for i in (0,1)]
    for ax,mat,key in zip(heat,mats,['Baseline','模块 B']):
        im=ax.imshow(mat,cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set(xlabel='Tail 深度',ylabel='Head 深度',title=key,xticks=range(6),yticks=range(6))
        for (i,j),v in np.ndenumerate(mat):
            ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>.55*limit else INK)
    fig.colorbar(im,ax=heat,aspect=25,pad=.03)
    fig.text(.055,.952,'(a)  多深度交互权重    |    '+case['pair'],color=INK,fontsize=14,weight='bold')
    cmap=LinearSegmentedColormap.from_list('signed',[BLUE,'#F3F1EA',ORANGE])
    for row,drug in enumerate(['Thiamine','Toloxatone'],1):
        sample=r['cases'][row]
        axes=[fig.add_subplot(gs[row,i]) for i in (0,1)]
        lim=max(abs(item[k])*100 for item in sample['brics'] for k in ('Baseline','Ours'))
        norm=Normalize(-lim,lim)
        for ax,k,label in zip(axes,['Baseline','Ours'],['Baseline','Unified Ours']):
            draw_mol(ax,sample,k,cmap,norm)
            ax.set_title(drug+'   ·   '+label)
        bar=fig.add_axes([.14,axes[0].get_position().y0-.018,.39,.012])
        fig.colorbar(plt.cm.ScalarMappable(norm,cmap),cax=bar,orientation='horizontal',
                     label='遮挡前 − 遮挡后 · 真类概率变化（百分点）')
    fig.text(.055,.645,'(b)  冷药片段遮挡    |    每行使用独立色标',color=INK,fontsize=14,weight='bold')
    ax=fig.add_subplot(gs[:,2])
    # Choose the case with the most projectable targets, independent of the effect size.
    chosen=max(r['cases'],key=lambda c:sum(t['in_vocabulary'] for t in c['targets']))
    values=sorted(chosen['targets'],key=lambda t:-t['Ours'])[:12]
    x=np.arange(len(values))
    for j,(k,color,label) in enumerate([('B',BLUE,'模块 B'),('Ours',ORANGE,'Unified Ours')]):
        ax.barh(x+(j-.5)*.33,[t[k]*100 for t in values],height=.30,color=color,label=label)
    ax.set(yticks=x,yticklabels=[t['target'] for t in values],xlabel='移除单个靶点后的真类概率降幅（百分点）')
    ax.invert_yaxis()
    ax.axvline(0,lw=.8,color=GRAY)
    ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.041))
    title(ax,'(c)  靶点逐一移除 · '+chosen['drug']+'\n'+chosen['pair'],'x')
    return fig



def fig11(plt,r):
    fig,(ax,b,c)=plt.subplots(1,3,figsize=(17,5.6),width_ratios=[1.28,1,1])
    fig.subplots_adjust(left=.05,right=.985,top=.82,bottom=.26,wspace=.27)
    tab=pd.DataFrame(r['shapley']).groupby(['slice','metric']).mean(numeric_only=True)*100
    x=np.arange(8)+np.repeat(np.arange(4)*.4,2)
    data=tab.loc[[(g,k) for g in ('All','Tail','G3','Missing') for k in ('AP','F1')]]
    pos,neg=np.zeros(8),np.zeros(8)
    for k,color in zip('ABC',[BLUE,TEAL,ORANGE]):
        v=data[k].to_numpy()
        ax.bar(x,v,color=color,width=.82,bottom=np.where(v>0,pos,neg),label=k)
        pos+=np.maximum(v,0)
        neg+=np.minimum(v,0)
    for xi,y,total in zip(x,pos,data.gain):
        ax.text(xi,y+.45,f'{total:+.1f}',ha='center',fontsize=8.6)
    ax.set(xticks=x,xticklabels=['AP','F1']*4,ylabel='边际贡献（百分点）',ylim=(min(neg)-.2,max(pos)*1.16))
    for xi,t in zip(x[::2],['总体','长尾','G3','无靶点']):
        ax.text(xi+.5,-.15,t,ha='center',transform=ax.get_xaxis_transform())
    ax.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.21))
    title(ax,'(a)  精确 Shapley 贡献与总增益')
    for axis,curves,names,colors,caption in [
        (b,r['curves'][:2],['Baseline','Unified Ours'],[BLUE,ORANGE],'(b)  片段节点遮挡'),
        (c,r['curves'][2:],['靶点','近邻'],[TEAL,INK],'(c)  靶点与近邻删除')]:
        notes=[]
        for d,label,color in zip(curves,names,colors):
            xx=np.array(d['grid'])*(100 if axis==b else 1)
            for typ,ls in [('ordered','-'),('random','--')]:
                axis.plot(xx,np.array(d[typ])*100,ls,marker='o' if ls=='-' else 'x',color=color,
                          label=label+(' · 排序' if ls=='-' else ' · 随机'),lw=2,ms=5)
            notes.append(f"{label}   ΔAUC {d['auc']*100:+.2f} pp    p {d['p']:.2g}")
        axis.set(xlabel='被遮挡片段比例（%）' if axis==b else '移除数量（至多为可用数）',ylabel='平均真类概率（%）',xticks=xx)
        axis.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2,frameon=False,fontsize=9)
        title(axis,caption)
        axis.text(0,1.16,'\n'.join(notes),transform=axis.transAxes,fontsize=9,color=GRAY)
    return fig

def fig12(plt,r):
    fig,(ax,b,c)=plt.subplots(1,3,figsize=(18,6.4),width_ratios=[1,1,1.35])
    fig.subplots_adjust(left=.085,right=.986,top=.85,bottom=.19,wspace=.30)
    names=MODELS[:-1]
    x=np.arange(len(names))
    for j,(metric,color) in enumerate(zip(('AP','F1'),(TEAL,ORANGE))):
        y=x+(j-.5)*.36
        def fetch(key):
            return pd.DataFrame([z for z in r[key] if z['model']=='Sigmoid' and z['metric']==metric])
        df=fetch('bootstrap')
        ax.errorbar(df.delta*100,y,xerr=np.array([df.delta-df.lo,df.hi-df.delta])*100,fmt='o',ms=4,
                    color=color,capsize=2,label=metric)
        df=fetch('wilcoxon')
        bars=b.barh(y,-np.log10(df.q),height=.32,color=color)
        b.bar_label(bars,labels=[f'{v:.2f}' for v in df.r],padding=3,fontsize=8)
    ax.axvline(0,color=GRAY,ls='--')
    ax.set(yticks=x,yticklabels=[LABEL[k] for k in names],xlabel='相对各对照的增益（百分点）')
    ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.13))
    title(ax,'(a)  冷药簇配对区间 · 95% CI','x')
    b.set(yticks=x,yticklabels=[],xlabel='−log₁₀(q)    |    条末数字为秩双列相关 r',xlim=(0,16))
    for q,color in zip((.05,.001),(INK,GRAY)):
        b.axvline(-np.log10(q),color=color,ls=':',lw=1.2,label='q = '+str(q))
    b.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.13))
    title(b,'(b)  类别配对检验 · BH 校正','x')
    for axis in [ax,b]:
        axis.set_ylim(10.7,-.7)
    fr=r['friedman'][0]
    cd=fr['CD']
    ranks=sorted(fr['ranks'].items(),key=lambda z:z[1])
    c.set(xlim=(-3,16),ylim=(-.5,10))
    c.axis('off')
    c.set_title('(c)  Macro-AP 平均秩 · 越小越好',loc='left',fontsize=13,color=INK,pad=15)
    c.plot([1,12],[8,8],color=INK)
    for i in range(1,13):
        c.plot([i,i],[8,8.15],color=INK,lw=1)
        c.text(i,8.35,str(i),ha='center',fontsize=9)
    c.plot([1,1+cd],[9.35]*2,'|-',color=ORANGE,ms=10)
    c.text(1.5+cd,9.35,f'CD = {cd:.3f}   (α = 0.05)',va='center')
    for j,(key,v) in enumerate(ranks):
        left=j<6
        y=5.55-.91*(j if left else 11-j)
        edge=1.35 if left else 11.65
        color=ORANGE if j==0 else INK
        c.plot([v,v,edge],[8,y,y],color=color,lw=.9)
        c.text(edge-.15 if left else edge+.15,y,f'{LABEL[key]}  {v:.2f}',ha='right' if left else 'left',
               va='center',color=color,fontsize=9.2,weight='bold' if j==0 else 'normal')
    last=-1
    level=0
    for j,(_,v) in enumerate(ranks):
        end=max(i for i,(_,u) in enumerate(ranks) if u-v<=cd)
        if end>max(j,last):
            c.plot([v-.05,ranks[end][1]+.05],[7.7-.27*level]*2,color=TEAL,lw=4,solid_capstyle='round')
            level+=1
        last=end
    c.text(6.5,-.22,'绿色横线连接秩差未超过临界值的模型',ha='center',fontsize=10,color=TEAL)
    return fig


def render(r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
        'pdf.fonttype':42,'font.size':10.5,'axes.titleweight':'bold','axes.spines.top':False,
        'axes.spines.right':False,'text.color':'#20323D','axes.labelcolor':'#20323D'})
    names=['intrinsic_gates_and_decomp','molecular_and_target_explain','shapley_and_faithfulness','statistical_significance']
    files=[]
    for n,(name,func) in enumerate(zip(names,[fig9,fig10,fig11,fig12]),9):
        fig=func(plt,r)
        base=FIG/f'fig{n}_{name}'
        png,pdf=base.with_suffix('.png'),base.with_suffix('.pdf')
        fig.savefig(png,dpi=300)
        fig.savefig(pdf)
        plt.close(fig)
        with Image.open(png) as im:
            assert abs(im.info['dpi'][0]-300)<1
            size=im.size
            im.load()
        assert b'Pages:' in subprocess.run(['pdfinfo',str(pdf)],capture_output=True,check=True).stdout
        preview=OUT/'checks'
        preview.mkdir(exist_ok=True)
        subprocess.run(['pdftoppm','-singlefile','-scale-to','1100','-png',str(pdf),str(preview/f'fig{n}')],capture_output=True,check=True)
        files.append(dict(name=name,pixels=size,png=a.sha(png),pdf=a.sha(pdf)))
        print('Verified',n,size)
    return files

def assemble():
    r={**read(OUT/'statistics.json'),**read(OUT/'intrinsic.json'),**read(OUT/'faith.json')}
    from scipy.special import logsumexp
    for z in r['mcnemar']:
        n=z['n01']+z['n10']
        z['log10_exact_p']=min(0,(math.log(2)+logsumexp(st.binom.logpmf(np.arange(min(z['n01'],z['n10'])+1),n,.5)))/math.log(10))
    csv('mcnemar',r['mcnemar'])
    csv('confidence_tests',[dict(seed=z['seed'],group=g,**z[g],U=z['U'],p=z['p'],cliff=z['cliff'])
                             for z in r['confidence_tests'] for g in ('annotated','missing')])
    csv('friedman',[dict(metric=z['metric'],model=k,rank=v,CD=z['CD'],chi2=z['chi2'],p=z['p'],
        separated_from_ours=abs(v-z['ranks']['Sigmoid'])>z['CD']) for z in r['friedman'] for k,v in z['ranks'].items()])
    enrich(r)
    r['figures']=render(r)
    report(r)
    save('summary',r)



def enrich(r):
    from rdkit import Chem
    graph=pickle.loads(a.GRAPH_CACHE.read_bytes())
    for case in r['cases'][1:3]:
        g=graph[case['drug']][1]
        src,dst=g.edge_index.numpy()
        bonds={tuple(sorted((int(i),int(j)))) for i,j in zip(src,dst) if i!=j and g.y[i]==g.y[j]==0}
        mol=Chem.MolFromSmiles(case['smiles'])
        assert bonds=={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in mol.GetBonds()}
    path=Path('data/drug_targets.csv')
    names={}
    if path.exists():
        names=pd.read_csv(path).dropna(subset=['target_name']).groupby('target_id').target_name.agg(lambda v:' | '.join(sorted(set(v)))).to_dict()
        r['target_display_only']=dict(path=str(path),sha256=a.sha(path))
    for item in [*r['loto'],*(t for c in r['cases'] for t in c['targets'])]:
        item['name']=names.get(item['target'])
        if not item['in_vocabulary']:
            # Removing an absent feature is exactly identity. Preserve numerical replay noise separately.
            item['replay_residual']=[item['B'],item['Ours']]
            assert max(map(abs,item['replay_residual']))<1e-4
            item['B']=item['Ours']=0.
    csv('loto',sorted(r['loto'],key=lambda z:-z['Ours']))
    scores=pd.DataFrame(r['loto'])
    scores=scores[scores.row.isin({v['row'] for v in r['rows']}) & scores.in_vocabulary]
    top=scores.groupby('target').agg(name=('name','first'),pairs=('row','size'),drugs=('drug','nunique'),
        mean_B=('B','mean'),mean_Ours=('Ours','mean')).reset_index().sort_values('mean_Ours',ascending=False)
    r['target_rank']=top.fillna({'name':''}).to_dict('records')
    csv('target_rank',top)
    frame=pd.DataFrame(r['drugs'])
    unique=frame.groupby(['drug','annotated'],as_index=False).confidence.mean()
    csv('unique_drugs',unique)
    x,y=[unique[unique.annotated==b].confidence.to_numpy() for b in (True,False)]
    u,p=st.mannwhitneyu(x,y,alternative='two-sided')
    r['unique_confidence']=dict(values=[x,y],annotated=dist(x),missing=dist(y),U=u,p=p,cliff=2*u/(len(x)*len(y))-1)
    r['annotated_unusable']=int((frame.annotated & ~frame.usable).sum())
    r['mean_abs_depth']=np.abs([z['depths'] for z in r['gates']]).mean(0)
    r['shapley_mean']=pd.DataFrame(r['shapley']).groupby(['slice','metric'],as_index=False).mean(numeric_only=True).drop(columns='seed').to_dict('records')
    csv('shapley_mean',r['shapley_mean'])
    r['model_means']=pd.DataFrame(r['audit']).groupby('model')[list(MET)].mean().to_dict('index')
    csv('model_means',[dict(model=k,**v) for k,v in r['model_means'].items()])
    r['deletion_curves']=[dict(method=z['method'],step=x,mean_deleted=n,ordered=p,random=q,
        drop=z['ordered'][0]-p,random_drop=z['random'][0]-q) for z in r['curves']
        for x,n,p,q in zip(z['grid'],z['sizes'],z['ordered'],z['random'])]
    csv('deletion_curves',r['deletion_curves'])
    csv('coattention',[dict(case=c['case'],model=k,head=i,tail=j,weight=v)
        for c in r['cases'] for k,m in c['attention'].items() for (i,j),v in np.ndenumerate(m['coattention'])])
    csv('cross_attention',[dict(case=c['case'],model=k,layer=g['block'],direction=g['direction'],
        source=i,destination=j,head0=w[0],head1=w[1]) for c in r['cases'] for k,m in c['attention'].items()
        for g in m['brics'] for (i,j),w in zip(g['edges'],g['weights'])])
    for f in r['friedman']:
        f['not_separated']=[k for k,v in f['ranks'].items() if k!='Sigmoid' and abs(v-f['ranks']['Sigmoid'])<=f['CD']]



def report(r):
    audit=pd.DataFrame(r['audit'])
    assert len(audit)==36 and audit.error.max()<1e-6
    n=int(audit[audit.model=='Sigmoid'].n.sum())
    err=max(x['error'] for x in r['shapley'])
    assert err<1e-12
    rules=dict(bootstrap='2026, 2000 draws per split, multinomial over unique cold IDs, equal seed mean, percentile CI, two-sided sign tails with +1; fixed 86 classes, unsupported AP/F1 zero.',
        inference='eval FP32; raw Bio2RDF annotation distinct from usable train projection. Confidence averaged across layers and rows per seed-drug and then by unique drug.',
        game='Shapley over eight archived protocols. Pair interaction is the mean second difference with and without the third module. Tail uses all rows, other slices use present classes.',
        deletion='Seed 42, 80 per G group, multiple fragments and >=2 in-vocabulary targets, >=5 weighted neighbors. Five random orders. AUC of random minus ranked true probability on normalized grid. Signed-rank test on paired cold-drug means.',
        testing='BH per metric across 17 contrasts. Rank-biserial drops zero differences. Paired t with exact Hedges correction df=2. McNemar n01 favors focal model. Underflow p=0 accompanied by log10_exact_p.')
    r['protocol']=rules
    u=r['unique_confidence']
    md=['# Stage 9　冻结模型解释与配对检验','',
        f"共核对 12 个模型 × 3 种子，{n:,} 条种子内配对记录。行号重排 {audit.reordered.sum()} 条，标签全等，归档 F1/AP 最大误差 {audit.error.max():.2e}。全量 FP32 回放最大概率偏差 {max(z['replay_max'] for z in r['gates']):.2e}，局部无扰动复核 {r['max_replay_error']:.2e}。未训练或重选参数。",
        '', '## 1　联合比较','',
        '均值按种子等权，增益为 Unified Ours 减去该行模型，单位为百分点。方括号为逐比较的 95% 冷药簇区间。','',
        '|模型|AP %|F1 %|ΔAP [95% CI]|ΔF1 [95% CI]|AP q|F1 q|','|---|---:|---:|---:|---:|---:|---:|']
    for k in MODELS:
        v=r['model_means'][k]
        row=f"|{LABEL[k]}|{100*v['AP']:.2f}|{100*v['F1']:.2f}|"
        values=[f"{z['delta']*100:+.2f} [{z['lo']*100:.2f}, {z['hi']*100:.2f}]" for z in r['bootstrap']
                if z['model']=='Sigmoid' and z['reference']==k and z['metric'] in MET[:2]]
        values.extend(f"{z['q']:.2g}" for z in r['wilcoxon'] if z['model']=='Sigmoid' and z['reference']==k)
        md.append(row+'|'.join(values or ['—']*4)+'|')
    md+=['','每种子按冷药 ID 整簇有放回抽样 2,000 次，随机种子 2026。所有模型共享抽样。AP 按同分阈值精确累计，固定 86 类，抽空的类按零计。经验双侧 p 使用两端较小计数加一再除以 2,001 后乘二。ECE15 越低越好。区间未作多重比较校正。',
         '', '86 类先跨种子平均，再做双侧 Wilcoxon。每指标对 17 个不同对比作 BH 校正。类别共享样本与训练过程，不能视作 86 个独立数据集。']
    for v in r['friedman']:
        md+=['',f"{v['metric']} 的 Friedman χ²(11) = {v['chi2']:.2f}，p = {v['p']:.3g}。终版平均秩 {v['ranks']['Sigmoid']:.3f}，CD = {v['CD']:.3f}。与 {'、'.join(LABEL[k] for k in v['not_separated'])} 的秩差未超过 CD。"]
    m=r['mcnemar'][3]
    t=r['paired_t'][12:14]
    md+=['',f"相对 Baseline，终版独对 {m['n01']:,} 次，独错 {m['n10']:,} 次。McNemar 连续性校正 χ² = {m['chi2']:.2f}，OR = {m['OR']:.3f}，精确双侧 log10(p) = {m['log10_exact_p']:.2f}。同药与跨种子记录可能重复，样本检验仅为辅助。三种子配对 t 检验 df = 2，AP p = {t[0]['p']:.4g}，F1 p = {t[1]['p']:.4g}。详细效应量及递进台阶见 tables/。",
         '', '## 2　模型内部信号','',
         '第 0–5 层平均绝对注入系数为 '+ '、'.join(f'{x:.3f}' for x in r['mean_abs_depth'])+'。第 4 层最大。seed 1005 的符号与另外两颗相反，图 9 保留方向和离散度。',
         '',f"按药物先平均层与测试搭档，再跨种子去重。有靶点 {u['annotated']['n']} 药，门控中位数 {u['annotated']['median']:.3f}。无靶点 {u['missing']['n']} 药，中位数 {u['missing']['median']:.3f}。双侧 Mann–Whitney p = {u['p']:.3g}，Cliff’s δ = {u['cliff']:.3f}（有减无）。{r['annotated_unusable']} 个有注释的种子–药物记录无法投影。掩码切换真实与预测信号，置信度调节强度。",
         '', '按 Baseline → B → 锁定角色先验 → 自适应检索顺序求真类概率差。各项占比以所在切片的平均终版概率为分母。A 的平均增量可为负，排序指标仍可提高。分解使用终版的逐种子先验，Shapley 使用归档联盟，两种口径分别回答不同问题。',
         '', '## 3　精确 Shapley 与两两交互','',
         f'最大效率误差 {err:.3g}。下表均为百分点。交互为加入第三模块前后两次二阶差分的均值。完整联盟包含自适应门控，数值解释归档方案整体，不能单独归因于架构。','',
         '|切片|指标|A|B|C|AB 交互|AC 交互|BC 交互|总增益|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for z in r['shapley_mean']:
        md.append(f"|{z['slice']}|{z['metric']}|"+'|'.join(f'{100*z[k]:+.2f}' for k in ['A','B','C','AB','AC','BC','gain'])+'|')
    md+=['','## 4　局部遮挡与忠实度','',
         '固定 seed 42，G1/G2/G3 各 80 对，覆盖 61 颗冷药。入选要求至少两个片段、两个词表内靶点和五个有权重近邻。只置零片段节点输入，保留原子、边及指纹。靶点删除沿用训练词表、IDF、SVD，全部不可用时切回结构预测。近邻删除重算候选补位与门控，随机删除从原有效贡献者抽取。角色计数固定。',
         '', '排序依据为单次遮挡的真类概率降幅或原近邻权重。横轴归一至 [0,1]，ΔAUC 为随机减排序，正值表示排序删除破坏更大。随机重复 5 次。充分性缺口为原概率减仅保留前半片段或首个靶点、首个近邻时的概率，越小越好。p 按冷药内平均后做双侧配对 Wilcoxon。','',
         '|证据|ΔAUC pp|p|充分性缺口 pp|随机缺口 pp|充分性 p|','|---|---:|---:|---:|---:|---:|']
    for z in r['curves']:
        md.append(f"|{z['method']}|{z['auc']*100:.3f}|{z['p']:.3g}|{z['suff_gap']*100:.3f}|{z['random_suff_gap']*100:.3f}|{z['suff_p']:.3g}|")
    md+=['','片段与靶点的第一步使用单次遮挡排序，存在选择效应。曲线衡量模型对扰动的依赖，不能验证生物因果。Stage 8 案例仅用于说明，未用于调参。CoAttention 为有符号原始值，峰值以绝对值定义，索引从 0 开始。','']
    for z in r['cases']:
        md.append(f"- {z['pair']}，行 {z['row']}。深度峰值 {z['attention']['Baseline']['peak_abs']} → {z['attention']['B']['peak_abs']}，{len(z['brics'])} 个片段，{sum(t['in_vocabulary'] for t in z['targets'])}/{len(z['targets'])} 个靶点进入词表。")
    md+=['','Thiamine 的两个靶点都不在该种子词表，不能将此案例归因于实际输入的靶点。Toloxatone 的节点 15 遮挡后，终版真类概率下降 %.2f 个百分点。靶点名仅按本地元数据中相同 BE ID 补注，不参与模型输入。排名须结合支持药物数阅读。'%(100*r['cases'][2]['brics'][0]['Ours']),
         '', '逐例证据见 tables/brics.csv、loto.csv、target_rank.csv、coattention.csv、cross_attention.csv。逐种子和全部统计检验见 tables/ 与 summary.json。']
    (OUT/'summary.md').write_text('\n'.join(md)+'\n',encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part',choices=['all','stats','intrinsic','faith','report'],default='all')
    part=parser.parse_args().part
    if part!='report':
        stage6.setup_cuda()
    for key,fn in [('stats',stats_run),('intrinsic',intrinsic_run),('faith',faith_run),('report',assemble)]:
        if part in ('all',key):
            fn()


"""Independent NumPy/SciPy implementation of the published VCC 2026 formulas."""
from pathlib import Path
from argparse import ArgumentParser
import csv
import json
import math
from hashlib import sha256

import h5py
import numpy as np
from scipy import sparse
from scipy.stats import false_discovery_control, norm, rankdata, tiecorrect

ROOT=Path(__file__).resolve().parent
CTRL='non-targeting'
METRICS=('pds_cosine','expr_mse_unbiased_capped_norm','de_wilcoxon_lfc_nmae',
         'de_wilcoxon_direction_fidelity_yield_raw','de_wilcoxon_direction_reach_raw',
         'de_wilcoxon_sig_jaccard')
LOWER={METRICS[1],METRICS[2]}

def read(path):
    with h5py.File(path) as f:
        tags=f['obs/target'].asstr()[:]
        genes=f['var/_index'].asstr()[:]
        h=f['X']
        x=sparse.csr_matrix((h['data'][:],h['indices'][:],h['indptr'][:]),shape=tuple(h.attrs['shape'])).toarray()
    assert np.all(x>=0) and np.all(x==np.rint(x))
    assert np.all(x.sum(1)>0) and len(genes)==len(set(genes))
    return {t:x[tags==t].astype(np.float64) for t in sorted(set(tags))},genes

def aggregate(group):
    count=group.sum(axis=0)
    depth=count.sum()
    mean=np.log1p(50_000*count/depth)
    n=len(group)
    if n<2:
        return mean,0.
    minus=group.sum(1)
    deleted=np.log1p(50_000*(count[None,:]-group)/(depth-minus[:,None]))
    trace=(n-1)/n*np.square(deleted-deleted.mean(axis=0)).sum()
    return mean,float(trace)

def cpm(group):
    return group/group.sum(axis=1,keepdims=True)*1e6

def rank_test(a,b,mask):
    a,b=a[:,mask],b[:,mask]
    m,n=len(a),len(b)
    ranks=rankdata(np.vstack([a,b]),axis=0,method='average')
    tie=np.fromiter((tiecorrect(r) for r in ranks.T),dtype=float,count=ranks.shape[1])
    center=m*(m+n+1)/2
    scale=np.sqrt(m*n*(m+n+1)*tie/12)
    z=np.divide(ranks[:m].sum(0)-center,scale,out=np.zeros_like(scale),where=scale>0)
    p=2*norm.sf(np.abs(z))
    q=false_discovery_control(p,method='bh')
    lfc=np.log2((a.mean(0)+1e-9)/(b.mean(0)+1e-9))
    return p,q,lfc

def make_de(groups,controls,mask,targets):
    all_cpm=cpm(controls)
    return {t:rank_test(cpm(groups[t]),all_cpm,mask) for t in targets}

def divide(num,den):
    return num/den if den>0 else None

def compute(pred, real, genes, own=False, anchor_gate=None):
    targets=sorted(set(real)-{CTRL})
    assert set(pred)==set(real) and all(t in genes for t in targets) and len(targets)>1
    lp,cp=zip(*(aggregate(pred[t]) for t in targets))
    lr,cr=zip(*(aggregate(real[t]) for t in targets))
    lp,lr,cp,cr=map(np.asarray,(lp,lr,cp,cr))
    real_base,base_j=aggregate(real[CTRL])
    baseline=aggregate(pred[CTRL])[0] if own else real_base
    # PDS excludes the full panel's target genes.
    select=~np.isin(genes,targets)
    pd=(lp-baseline)[:,select]
    rd=(lr-real_base)[:,select]
    lengths=np.linalg.norm(pd,axis=1)[:,None]*np.linalg.norm(rd,axis=1)
    similarities=np.divide(pd@rd.T,lengths,out=np.zeros_like(lengths),where=lengths>0)
    diagonal=np.diag(similarities)
    matches=np.isclose(similarities,diagonal[:,None],rtol=0,atol=1e-12)
    ranks=((similarities>diagonal[:,None])&~matches).sum(1)+(matches.sum(1)-1)*.5
    pds=1-ranks/(len(targets)-1)
    # Unbiased abundance error excludes only the row's own target gene.
    keep=np.asarray([genes!=t for t in targets])
    weight=keep/keep.sum(1,keepdims=True)
    bar=(lp*weight).sum(0)/np.maximum(weight.sum(0),1e-15)
    spread=(np.square(lp-bar)*weight).sum()
    cap=np.minimum(cp,cr)
    limit=min(1.,spread/max(np.sum(cap/keep.sum(1)),1e-15))
    num=(np.square(lp-lr)*weight).sum(1)-(limit*cap+cr)/keep.sum(1)
    den=(np.square(lr-real_base)*weight).sum(1)-(cr+base_j)/keep.sum(1)
    ratio=divide(float(num.sum()),float(den.sum()))

    pred_control=pred[CTRL] if own else real[CTRL]
    de_mask=cpm(real[CTRL]).mean(0)>5
    detected=genes[de_mask]
    pred_de=make_de(pred,pred_control,de_mask,targets)
    real_de=make_de(real,real[CTRL],de_mask,targets)
    detail=[]
    for idx,t in enumerate(targets):
        pval,pq,plfc=pred_de[t]
        _,rq,rlfc=real_de[t]
        off=detected!=t
        rs=(rq<.05)&off
        ps=(pq<.05)&off
        adjudicable=np.isfinite(rlfc)&(rlfc!=0)&off
        same=adjudicable&(np.sign(rlfc)==np.sign(plfc))
        pred_calls=ps&adjudicable
        fidelity=divide(int((pred_calls&same).sum()),max(int(pred_calls.sum()),int(rs.sum())))
        ordered=np.lexsort((detected,-np.abs(plfc),pval,pq,~ps))
        ord_=ordered[rs[ordered]&adjudicable[ordered]]
        k=np.arange(1,len(ord_)+1)
        reaches=k[np.cumsum(same[ord_])>=.90*k]
        reach=divide(int(reaches.max(initial=0)),int(rs.sum()))
        jaccard=divide(int((rs&ps).sum()),int((rs|ps).sum()))
        gate=rs & np.isfinite(rlfc)
        if anchor_gate is not None:
            gate=np.isin(detected,anchor_gate[t])&np.isfinite(rlfc)&off
        normal=divide(float(np.abs(rlfc[gate]-plfc[gate]).sum()),float(np.abs(rlfc[gate]).sum())) if gate.sum()>=10 else None
        detail.append(dict(perturbation=t,pds_cosine=float(pds[idx]),lfc_nmae=normal,
                           direction_fidelity=fidelity,direction_reach=reach,
                           sig_jaccard=1. if jaccard is None else jaccard,observed_de=int(rs.sum())))
    def avg(key):
        x=[r[key] for r in detail if r[key] is not None]
        return float(np.mean(x)) if x else None
    values=dict(zip(METRICS,[float(np.mean(pds)),ratio,avg('lfc_nmae'),avg('direction_fidelity'),
                              avg('direction_reach'),avg('sig_jaccard')]))
    return values,detail

def halves(groups,seed):
    rng=np.random.default_rng(seed)
    a,b={},{}
    for key,x in groups.items():
        ids=rng.permutation(len(x))
        half=len(ids)//2
        a[key],b[key]=x[ids[:half]],x[ids[half:]]
    return a,b

def reference(real,genes):
    eligible=cpm(real[CTRL]).mean(0)>5
    de=make_de(real,real[CTRL],eligible,sorted(set(real)-{CTRL}))
    active={t:set(genes[eligible][(q<.05)&np.isfinite(lfc)&(genes[eligible]!=t)]) for t,(_,q,lfc) in de.items()}
    seeds=np.random.default_rng(0).integers(0,2**31-1,size=5)
    vals=[]
    active={t:sorted(g) for t,g in active.items()}
    for seed in seeds:
        a,b=halves(real,int(seed))
        score,_=compute(a,b,genes,own=True,anchor_gate=active)
        vals.append(score)
    return {k:(float(np.mean([v[k] for v in vals if v[k] is not None]))
               if any(v[k] is not None for v in vals) else None) for k in METRICS},vals

def scale(raw,b,anchor):
    values={}
    why={}
    for key in METRICS:
        a,u,r=b[key],raw[key],anchor[key]
        if any(x is None or not math.isfinite(x) for x in (a,u,r)):
            why[key]='raw score or reference undefined'
            continue
        if (r-a)*(-1 if key in LOWER else 1)<=1e-12:
            why[key]='replicate anchor does not improve on the reference baseline'
            continue
        v=(u-a)/(r-a)
        if key==METRICS[1]:v=min(1,max(0,v))
        if key==METRICS[2]:v=max(-6,v)
        values[key]=v
    return dict(scaled=values,missing=why,combined=sum(values.values())/len(METRICS) if len(values)==len(METRICS) else None)

def run(experiment):
    out=experiment/'formula_recheck'
    out.mkdir(exist_ok=True)
    meta=json.loads((experiment/'prediction_manifest.json').read_text())
    protocol=ROOT/('评分复验协议.md' if experiment==ROOT else '刺激状态敏感性方案.md')
    results=dict(method='Independent implementation of published VCC 2026 metric formulas via NumPy/SciPy',
                 official_engine_execution=False,preset='vcc2026-equations-local',
                 protocol_sha256=sha256(protocol.read_bytes()).hexdigest(),data=meta,stages={})
    scores=[]
    for split,arms in [('dev',['static','adapter','adapter_half','mean','mean_half','ridge','ridge_half']),
                       ('test',['static','zero','mean','ridge'])]:
        root=experiment/'predictions'/split
        real,genes=read(root/'real.h5ad')
        baseline,bgen=read(root/'scale_baseline.h5ad')
        assert np.array_equal(genes,bgen)
        b,detail=compute(baseline,real,genes)
        r,anchors=reference(real,genes)
        if split=='test':arms=list(dict.fromkeys([*arms,results['selected']]))
        group=dict(reference_baseline=b,replicate_anchor=r,anchor_splits=anchors,arms={},
                   real_de_counts={row['perturbation']:row['observed_de'] for row in detail})
        results['stages'][split]=group
        for arm in arms:
            pred,genes2=read(root/f'{arm}.h5ad')
            assert np.array_equal(genes,genes2)
            x,rows=compute(pred,real,genes)
            group['arms'][arm]=dict(raw=x,**scale(x,b,r))
            scores.extend(dict(split=split,arm=arm,**item) for item in rows)
        if split=='dev':
            all_scales={k:row['combined'] for k,row in group['arms'].items()}
            if any(x is None for x in all_scales.values()):
                results['selected']='static'
                results['selection_reason']='parent retained because a six-metric score cannot be formed on this local validation panel'
            else:
                key=max(sorted(all_scales),key=lambda key:all_scales[key])
                results['selected']=key if all_scales[key]>all_scales['static'] else 'static'
    (out/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'逐扰动评分.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(scores[0]))
        w.writeheader();w.writerows(scores)
    print(json.dumps({k:{'within':val['real_de_counts'],'base':val['reference_baseline'],'anchor':val['replicate_anchor'],
                         'arms':{a:result['raw'] for a,result in val['arms'].items()}}
                     for k,val in results['stages'].items()},indent=2),flush=True)
if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--experiment',type=Path,default=ROOT)
    cli.add_argument('--real',type=Path)
    cli.add_argument('--prediction',type=Path)
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    if args.real or args.prediction:
        if not args.real or not args.prediction:
            cli.error('--real and --prediction are required together')
        observed,genes=read(args.real)
        predicted,panel=read(args.prediction)
        if not np.array_equal(genes,panel):
            cli.error('Prediction and reference gene axes differ')
        raw,detail=compute(predicted,observed,genes)
        result=dict(method='published VCC 2026 formulas; independent implementation',raw=raw,by_perturbation=detail)
        serialized=json.dumps(result,indent=2,ensure_ascii=False)
        if args.output:args.output.write_text(serialized,encoding='utf-8')
        print(serialized)
    else:
        run(args.experiment.resolve())


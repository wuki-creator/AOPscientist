"""Paired AOP readout and virtual-cell update ablation on GSE120805."""
from pathlib import Path
from hashlib import sha256
import argparse
import itertools
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--aop-input', type=Path, default=HERE.parent)
parser.add_argument('--model-dir', type=Path, default=HERE.parent.parent / '虚拟细胞RSI验证_20261203')
parser.add_argument('--out', type=Path, default=HERE)
args = parser.parse_args()
sys.path.insert(0, str(args.model_dir.absolute()))
from model import ConditionalVAE

SEEDS = (0, 1, 2, 3, 42)
LABELS = ('flat_static', 'aop_static', 'flat_update', 'aop_update')
PANELS = {'e2f': 'HALLMARK_E2F_TARGETS', 'ros': 'HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY'}
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def read_input():
    evidence = args.aop_input / 'evidence'
    samples = pd.read_csv(args.aop_input / 'sample_routes.csv')
    raw = pd.read_csv(evidence / 'counts.txt.gz', sep='\t', index_col=0)
    assert len(samples) == len(set(samples.geo)) == 70 and set(raw.columns) == set(samples['sample'])
    cpm = raw.loc[:, samples['sample']].to_numpy(dtype=np.float64)
    cpm /= cpm.sum(axis=0) / 1e6
    hgnc = pd.read_csv(evidence/'hgnc.tsv', sep='\t', usecols=['symbol', 'ensembl_gene_id'])
    symbols = hgnc.dropna().drop_duplicates('symbol', keep=False).set_index('symbol').ensembl_gene_id
    terms = dict((x[0], x[2:]) for x in (row.split('\t') for row in (evidence/'hallmark.gmt').read_text().splitlines()))
    terms = {key: set(symbols.reindex(terms[name]).dropna()) for key, name in PANELS.items()}
    return samples, raw.index, cpm, terms

def torch_array(a):
    return torch.as_tensor(a, dtype=torch.float32)

def fit_candidates(x, y, query, masks, decompose, seed):
    torch.manual_seed(seed)
    parent = ConditionalVAE(y.shape[1], x.shape[1], latent=8, hidden=32)
    center = y.mean(axis=0)
    scale = np.maximum(y.std(axis=0), .10)
    tx, ty, tq = map(torch_array, (x, (y-center)/scale, query))
    weights = np.full(y.shape[1], 1/y.shape[1])
    if decompose:
        weights *= .50
        for mask in masks.values():
            weights[mask] += .25 / mask.sum()
    weights = torch_array(weights)
    opt = torch.optim.Adam(parent.parameters(), lr=.003)
    for _ in range(80):
        pred, (qm, qv), (pm, pv) = parent(ty, tx)
        kl = .5 * (pv-qv+(qv.exp()+(qm-pm).square())/pv.exp()-1).sum(-1)
        loss = ((pred-ty).square() @ weights).mean() + .0001*kl.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        train_z, _ = parent._split(parent.prior(tx))
        query_z, _ = parent._split(parent.prior(tq))
        head = parent.decoder.net[-1]
        train_hidden = parent.decoder.net[:-1](torch.cat([train_z, tx], dim=1))
        query_hidden = parent.decoder.net[:-1](torch.cat([query_z, tq], dim=1))
        raw = head(query_hidden).numpy()*scale+center
        residual = ty-head(train_hidden)
    adapter = nn.Sequential(nn.Linear(32,4,bias=False), nn.Linear(4,y.shape[1],bias=False))
    nn.init.zeros_(adapter[1].weight)
    opt = torch.optim.Adam(adapter.parameters(), lr=.008)
    for _ in range(30):
        err = adapter(train_hidden)-residual
        loss = (err.square() @ weights).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    offset = adapter(query_hidden).detach().numpy()*scale
    ridge = Ridge(alpha=1).fit(x,y).predict(query)
    avg = np.repeat(center[None,:],len(query),axis=0)
    return raw, {'residual_rank4':raw+offset, 'ridge':ridge, 'mean':avg}

def metrics(pred, truth, masks):
    diff = pred-truth
    p = pred-pred.mean(axis=1,keepdims=True)
    t = truth-truth.mean(axis=1,keepdims=True)
    norm = np.linalg.norm(t,axis=1)*np.linalg.norm(p,axis=1)
    pcc = np.divide(np.sum(p*t,axis=1),norm,out=np.zeros(len(p)),where=norm>1e-12)
    panels = {key:np.abs(diff[:,mask].mean(axis=1)) for key,mask in masks.items()}
    return dict(panel_mae=(panels['e2f']+panels['ros'])/2, e2f=panels['e2f'], ros=panels['ros'],
                transcript_mae=np.abs(diff).mean(axis=1), pcc=pcc)

def select(parent, candidates, truth, masks, trace):
    """Score inner and outer; no access to the final test outcomes."""
    opts = {}
    for name, scores in candidates.items():
        proposals = []
        for w in (.5,1.):
            blend = (1-w)*parent + w*scores
            score = metrics(blend[:2], truth[:2], masks)['panel_mae'].mean()
            proposals.append((score, w, blend))
            trace.append(dict(stage='inner', family=name, weight=w, panel_mae=score))
        opts[name] = min(proposals,key=lambda t:(t[0],t[1]))
    base = metrics(parent[2:4],truth[2:4],masks)
    panel_base = base['panel_mae'].mean()
    mae_base = base['transcript_mae'].mean()
    trace.append(dict(stage='outer', family='parent', weight=0., panel_mae=panel_base,
                      transcript_mae=mae_base, accepted=True))
    eligible = [(panel_base,'parent',0.,parent)]
    for name, (_, w, blend) in opts.items():
        m = metrics(blend[2:4],truth[2:4],masks)
        panel,mae=m['panel_mae'].mean(),m['transcript_mae'].mean()
        passed = panel < panel_base and mae <= 1.01*mae_base
        trace.append(dict(stage='outer',family=name,weight=w,panel_mae=panel,
                          transcript_mae=mae,accepted=bool(passed)))
        if passed: eligible.append((panel,name,w,blend))
    _,name,w,blend=min(eligible,key=lambda t:(t[0],t[1]))
    for row in trace:
        row['selected'] = row['stage']=='outer' and (row['family'],row['weight']) == (name,w)
    return blend

def paired_summary(frame):
    by_level=frame.groupby(['level','arm']).mean(numeric_only=True)
    summary={'scores':{},'paired_effects':{}}
    for metric in ('panel_mae','e2f','ros','transcript_mae','pcc'):
        w=by_level[metric].unstack()
        summary['scores'][metric]=w.mean().to_dict()
        s,a,f,u=(w[name] for name in LABELS)
        sign=1 if metric=='pcc' else -1
        effects={
            'aop_average':((a-s)+(u-f))/2,
            'update_average':((f-s)+(u-a))/2,
            'interaction':(u-a)-(f-s),
            'aop_at_fixed_model':a-s, 'aop_with_update':u-f,
            'update_with_aop':u-a, 'update_without_aop':f-s,
            'combined_vs_flat_static':u-s,
            'combined_vs_zero':u-w['zero'],
            'combined_vs_ridge':u-w['ridge']}
        rng=np.random.default_rng(2026)
        draws=rng.integers(0,len(w),(10000,len(w)))
        summary['paired_effects'][metric]={}
        for name,d in effects.items():
            values=d.to_numpy()*sign
            interval=np.quantile(values[draws].mean(axis=1),(.025,.975))
            summary['paired_effects'][metric][name]=dict(gain=float(values.mean()),
                level_block_interval=interval.tolist(), positive_levels=int((values>0).sum()),
                by_level=dict(zip(map(str,w.index),values.tolist())))
    return summary

def run():
    samples,genes,cpm,terms=read_input()
    levels=sorted(set(samples.level)-{0.})
    rates=sorted(samples['dose rate'].unique())
    is_rate={r:samples['dose rate'].eq(r).to_numpy() for r in rates}
    is_level={d:samples.level.eq(d).to_numpy() for d in [0.,*levels]}
    def features(level, rate):
        z=np.log1p(level)
        group=float(rate==rates[-1])
        return [z,z*z,group,z*group]
    rows,decisions,routes=[],[],[]
    for fold,test in enumerate(levels):
        inner,outer=(levels[(fold+i)%6] for i in (1,2))
        train=sorted(set(levels)-{test,inner,outer})
        for split,seed in enumerate(SEEDS):
            usage={}
            for rate in rates:
                sham=np.flatnonzero(is_rate[rate] & is_level[0.])
                assert len(sham)==5
                rotating=np.roll(sham,-split)
                usage[rate]={'training':rotating[:2],'validation':rotating[2:3],'test':rotating[3:]}
                routes.append(dict(level=test, rate=rate, seed=seed, inner_level=inner, outer_level=outer,
                                   train_levels=train, **{k:samples.geo.iloc[v].tolist() for k,v in usage[rate].items()}))
            chosen=cpm[:,np.concatenate([v['training'] for v in usage.values()])].mean(axis=1)>=1
            expr=np.log2(1+cpm[chosen]).T
            masks={k:genes[chosen].isin(g) for k,g in terms.items()}
            assert all(v.sum()>=10 for v in masks.values())
            ref={r:{k:expr[v].mean(axis=0) for k,v in use.items()} for r,use in usage.items()}
            x,y,q,t=[],[],[],[]
            for level,rate in itertools.product(train,rates):
                vals=expr[is_rate[rate]&is_level[level]]-ref[rate]['training']
                x.extend([features(level,rate)]*len(vals))
                y.extend(vals)
            for level,rate in itertools.product([inner,outer,test],rates):
                key='test' if level==test else 'validation'
                q.append(features(level,rate))
                t.append(expr[is_rate[rate]&is_level[level]].mean(axis=0)-ref[rate][key])
            x,y,q,t=map(np.asarray,(x,y,q,t))
            predicted={}
            for split_readouts,prefix in ((False,'flat'),(True,'aop')):
                p, candidates=fit_candidates(x,y,q,masks,split_readouts,seed)
                predicted[prefix+'_static']=p
                decision=[]
                predicted[prefix+'_update']=select(p,candidates,t,masks,decision)
                decisions.extend(dict(level=test,seed=seed,factor=prefix,**d) for d in decision)
            predicted.update(zero=np.zeros_like(t),ridge=candidates['ridge'])
            for name,p in predicted.items():
                m=metrics(p[4:],t[4:],masks)
                for idx,rate in enumerate(rates):
                    rows.append(dict(level=test,rate=rate,seed=seed,arm=name,genes=int(chosen.sum()),
                                     **{k:float(v[idx]) for k,v in m.items()}))
        print(f'Held-out level {fold+1}/6 done',flush=True)
    frame=pd.DataFrame(rows)
    assert len(frame)==360 and np.isfinite(frame.select_dtypes('number')).all().all()
    args.out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(args.out/'prediction_scores.csv',index=False)
    pd.DataFrame(decisions).to_csv(args.out/'selection_trace.csv',index=False)
    pd.DataFrame(routes).to_json(args.out/'split_manifest.json',orient='records',indent=2)
    summary=paired_summary(frame)
    summary['inputs']={file.name:sha(file) for file in [args.model_dir/'model.py', args.aop_input/'sample_routes.csv',
        *(args.aop_input/'evidence'/s for s in ['counts.txt.gz','hallmark.gmt','hgnc.tsv']),HERE/'实验协议.md']}
    summary['environment']={'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__}
    (args.out/'prediction_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary['scores'],indent=2))
if __name__=='__main__':
    run()


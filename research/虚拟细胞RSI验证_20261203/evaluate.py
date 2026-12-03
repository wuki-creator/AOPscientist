"""Protocol-locked, target-held-out comparison of five selection arms and two simple predictors."""
import csv, hashlib, json, platform, time
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import wilcoxon
import torch
from torch import nn
from model import ConditionalVAE, vae_loss

SEEDS=(0,1,2,3,42)
ARMS=('static','inner','outer','nested','random','mean','ridge')
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def per_target(pred,y,cis):
    valid=np.ones(y.shape,dtype=bool)
    mask=cis>=0
    valid[np.flatnonzero(mask),cis[mask]]=False
    n=valid.sum(1)
    a=(pred-(pred*valid).sum(1)[:,None]/n[:,None])*valid
    b=(y-(y*valid).sum(1)[:,None]/n[:,None])*valid
    denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    pcc=np.divide((a*b).sum(1),denom,out=np.zeros(len(y)),where=denom>1e-12)
    mae=(np.abs(pred-y)*valid).sum(1)/n
    nonzero=(y!=0)&valid
    sign=((np.sign(pred)==np.sign(y))&nonzero).sum(1)/np.maximum(1,nonzero.sum(1))
    return np.stack([pcc,mae,sign,(denom<=1e-12).astype(float)],axis=1)


def train(x,y,tr,seed):
    torch.manual_seed(seed)
    xx=(x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-5)
    avg=y[tr].mean(0); sd=np.maximum(y[tr].std(0),1e-4)
    tx=torch.tensor(xx,dtype=torch.float32)
    ty=torch.tensor((y[tr]-avg)/sd,dtype=torch.float32)
    enc=ConditionalVAE(y.shape[1],x.shape[1],latent=16,hidden=64)
    optim=torch.optim.Adam(enc.parameters(),lr=.001)
    for _ in range(100):
        for group in torch.randperm(len(tr)).split(64):
            recon,q,p=enc(ty[group],tx[tr][group])
            loss,_,_=vae_loss(recon,ty[group],q,p,beta=.0001)
            optim.zero_grad();loss.backward();optim.step()
    with torch.no_grad():
        mu,lv=enc._split(enc.prior(tx))
        noise=torch.randn(8,1,16)
        z=mu.unsqueeze(0)+noise*torch.exp(.5*lv).unsqueeze(0)
        inputs=torch.cat([z,tx.unsqueeze(0).expand(8,-1,-1)],dim=2)
        features=enc.decoder.net[:-1](inputs).mean(0)
        fixed=enc.decoder.net[-1](features)
    low=nn.Linear(64,4,bias=False); high=nn.Linear(4,y.shape[1],bias=False)
    nn.init.zeros_(high.weight)
    opt=torch.optim.Adam([*low.parameters(),*high.parameters()],lr=.001)
    for _ in range(30):
        for group in torch.randperm(len(tr)).split(64):
            change=high(low(features[tr][group]))
            loss=(fixed[tr][group]+change-ty[group]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
    base=fixed.numpy()*sd+avg
    adapter=base+high(low(features)).detach().numpy()*sd
    X=xx[tr].astype('d')
    reg=np.linalg.solve(X.T@X+len(tr)/32*np.eye(X.shape[1]),X.T@(y[tr]-avg))
    return base,{'adapter':adapter,'mean':np.broadcast_to(avg,y.shape),'ridge':avg+xx@reg}


def mix(base,components,rule):
    family,w=rule
    return base if family=='base' else (1-w)*base+w*components[family]


def choose(proposals,scores,dev):
    incumbent=('base',0.)
    ref=scores(incumbent,dev).mean(0)
    best=ref[0]; trace=[]
    for rule in proposals:
        p,ma=scores(rule,dev).mean(0)[:2]
        eligible=bool(ma<=ref[1]*1.01+1e-12 and p>ref[0])
        trace.append([*rule,float(p),float(ma),eligible])
        if eligible and p>best:
            best=p;incumbent=rule
    return incumbent,trace


def main():
    d=np.load('benchmark.npz')
    x,y,cis,ids=(d[k] for k in ('x','y','cis','ids'))
    order=np.argsort(ids); n_test=len(ids)//5; test=order[:n_test]; other=order[n_test:]
    seal=hashlib.sha256('\n'.join(ids[test]).encode()).hexdigest()
    detail=[]; logs=[]; metric={}; seed_summary=[]; splits=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        tmp=rng.permutation(other); m=len(tmp)//8
        inner,outer,tr=tmp[:m],tmp[m:2*m],tmp[2*m:]
        assert len(np.unique(np.concatenate([tr,inner,outer,test])))==len(ids)
        for name,subset in [('train',tr),('inner',inner),('outer',outer),('test',test)]:
            splits.extend((seed,name,key) for key in ids[subset])
        start=time.monotonic();base,parts=train(x,y,tr,seed);fit=time.monotonic()-start
        def score(rule,sub):
            f,w=rule
            pred=base[sub] if f=='base' else (1-w)*base[sub]+w*parts[f][sub]
            return per_target(pred,y[sub],cis[sub])
        rules={};trace={}
        for f in parts:
            rules[f],trace[f]=choose([(f,.5),(f,1.)],score,inner)
        outer_rule,outer_trace=choose([(f,1.) for f in parts],score,outer)
        nested,nested_trace=choose(list(dict.fromkeys(rules.values())),score,outer)
        randoms=[(str(rng.choice(list(parts))),float(rng.uniform())) for _ in range(6)]
        rand,rand_inner=choose(randoms,score,inner)
        rand,rand_outer=choose([rand],score,outer)
        locked={'static':('base',0.),'inner':rules['adapter'],'outer':outer_rule,'nested':nested,
                'random':rand,'mean':('mean',1.),'ridge':('ridge',1.)}
        # Test responses first used for scoring after all choices for this seed are fixed.
        for arm,rule in locked.items():
            per=score(rule,test)
            metric.setdefault(arm,[]).append(per)
            seed_summary.append([seed,arm,*per.mean(0).tolist()])
        logs.append(dict(seed=seed,train=len(tr),inner=len(inner),outer=len(outer),test=n_test,fit_seconds=fit,
                         test_hash=seal,choices=locked,inner_trace=trace,outer_trace=outer_trace,
                         nested_trace=nested_trace,random_inner=rand_inner,random_outer=rand_outer))
    avg={k:np.mean(v,axis=0) for k,v in metric.items()}
    rng=np.random.default_rng(59233)
    resamples=rng.integers(n_test,size=(5000,n_test))
    contrasts={}
    for arm in ARMS:
        if arm=='nested':continue
        delta=avg['nested'][:,0]-avg[arm][:,0];boot=delta[resamples].mean(1)
        rounded=np.round(delta,10)
        p=wilcoxon(rounded,alternative='two-sided').pvalue if np.any(rounded) else 1.
        ci=np.quantile(boot,[.025,.975])
        contrasts[arm]=dict(gain=float(delta.mean()),median=float(np.median(delta)),ci=ci.tolist(),p=float(p),
                            wins=int((rounded>0).sum()),ties=int((rounded==0).sum()),losses=int((rounded<0).sum()))
    ranked=sorted(contrasts,key=lambda a:contrasts[a]['p']); running=0.
    for i,a in enumerate(ranked):
        running=max(running,min(1.,(len(ranked)-i)*contrasts[a]['p']))
        contrasts[a]['p_holm']=running
    for i,group in enumerate(ids[test]):
        for arm in ARMS:
            detail.append([group,arm,*avg[arm][i].tolist()])
    with open('paired.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['anonymous_target','arm','delta_pcc','mae','sign_agreement','zero_norm_fraction']);w.writerows(detail)
    for filename,header,rows in [
        ('splits.csv',['seed','partition','anonymous_target'],splits),
        ('seeds.csv',['seed','arm','delta_pcc','mae','sign_agreement','zero_norm_fraction'],seed_summary)
    ]:
        with open(filename,'w',newline='') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    data=dict(source=json.loads(Path('source.json').read_text()),targets=n_test,seed_runs=len(SEEDS),
              evaluation='sealed-target-mean-v1',summary={k:v.mean(0).tolist() for k,v in avg.items()},contrasts=contrasts,
              environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__),
              test_hash=seal,code_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['protocol.md','prepare.py','evaluate.py','model.py']})
    Path('results.json').write_text(json.dumps(data,indent=2))
    Path('selection.json').write_text(json.dumps(logs,indent=2))
    print(json.dumps(data),flush=True)


if __name__=='__main__':main()


"""Predeclared three-round expression prediction revision experiment."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from evaluate import SEEDS,train,per_target,choose

d=np.load('benchmark.npz');x,y,cis,ids=(d[k] for k in ('x','y','cis','ids'))
order=np.argsort(ids);n=len(ids)//5;test=order[:n];rest=order[n:]
out={k:[] for k in ('directed','round1','static','random','ridge','two_stage')}
paths=[]
for seed in SEEDS:
    rng=np.random.default_rng(seed); perm=rng.permutation(rest); m=len(perm)//8
    I,O,T=perm[:m],perm[m:2*m],perm[2*m:]
    b,F=train(x,y,T,seed)
    stratum=(x[:,0]>np.median(x[T,0])).astype(int)
    scopes={'all':np.ones(len(y),bool),'low':stratum==0,'high':stratum==1}
    def blend(cur,f,w,scope):
        return np.where(scopes[scope][:,None],(1-w)*cur+w*F[f],cur)
    def sc(pred,idx):return per_target(pred[idx],y[idx],cis[idx])[:,0:2].mean(0)
    def original(rule,idx):
        f,w=rule
        pred=b if f=='base' else blend(b,f,w,'all')
        return per_target(pred[idx],y[idx],cis[idx])
    choices=[choose([(f,.5),(f,1)],original,I)[0] for f in F]
    f,w=choose(list(dict.fromkeys(choices)),original,O)[0]
    two=b if f=='base' else blend(b,f,w,'all')
    predictions={'two_stage':two,'static':b,'ridge':F['ridge']}
    for arm in ('directed','random'):
        cur=b
        for t,(ix,ox) in enumerate(zip(np.array_split(I,3),np.array_split(O,3)),1):
            ref=sc(cur,ox); proposals=[];itr=[];otr=[]
            for f in F:
                weights=(.5,1.)
                inn=[sc(blend(cur,f,k,'all'),ix)[0] for k in weights]
                itr.append([f,*map(float,inn)])
                wi=weights[int(np.argmax(inn)) if arm=='directed' else rng.integers(2)]
                for scope in scopes:
                    candidate=blend(cur,f,wi,scope);p,ma=sc(candidate,ox)
                    ok=bool(p>ref[0] and ma<=1.01*ref[1]+1e-12)
                    otr.append([f,wi,scope,float(p),float(ma),ok])
                    if ok:proposals.append((p,f,wi,scope))
            picked=None
            if proposals:
                z=max(proposals,key=lambda q:q[0]) if arm=='directed' else proposals[rng.integers(len(proposals))]
                _,f,wi,scope=z;cur=blend(cur,f,wi,scope);picked=[f,wi,scope]
            paths.append(dict(seed=seed,arm=arm,round=t,inner_n=len(ix),outer_n=len(ox),parent_pcc=float(ref[0]),parent_mae=float(ref[1]),selected=picked,inner=itr,outer=otr))
            if t==1 and arm=='directed':predictions['round1']=cur
        predictions[arm]=cur
    for arm,pred in predictions.items():out[arm].append(per_target(pred[test],y[test],cis[test]))
avg={k:np.mean(v,axis=0) for k,v in out.items()}
rng=np.random.default_rng(59233); draws=rng.integers(n,size=(5000,n)); cs={}
for k,v in avg.items():
    if k=='directed':continue
    di=avg['directed'][:,0]-v[:,0];rr=np.round(di,10)
    cs[k]=dict(gain=float(di.mean()),ci=np.quantile(di[draws].mean(1),[.025,.975]).tolist(),p=float(wilcoxon(rr).pvalue) if np.any(rr) else 1.)
rk=sorted(cs,key=lambda k:cs[k]['p']);last=0
for i,k in enumerate(rk):
    last=max(last,min(1.,cs[k]['p']*(len(rk)-i)));cs[k]['p_holm']=last
with open('recursive-paired.csv','w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['anonymous_target','arm','delta_pcc','mae','sign_agreement','zero_norm_fraction'])
    for k,v in avg.items():
        for target,row in zip(ids[test],v):wr.writerow([target,k,*row.tolist()])
Path('recursive-paths.json').write_text(json.dumps(paths,indent=1))
Path('recursive-results.json').write_text(json.dumps(dict(summary={k:v.mean(0).tolist() for k,v in avg.items()},contrasts=cs),indent=2))


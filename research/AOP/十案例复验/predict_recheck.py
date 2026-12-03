"""Repeat the virtual-cell comparison with the other acquisition stratum held out."""
import sys
import json
from pathlib import Path
from math import isfinite
import numpy as np
import pandas as pd
import torch

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'联合验证'))
sys.path.insert(0,str(root.parent/'KER训练期验证'))
import joint as previous
from ker_loss import directional_ker_loss

samples, genes, cpm, terms = previous.read_input()
levels=sorted(set(samples.level)-{0.})
rates=sorted(samples['dose rate'].unique())
rows,details,decisions=[],[],[]
def feature(lvl):
    z=np.log1p(lvl)
    return [z,z*z]
for src,dst in (rates,rates[::-1]):
    source=samples['dose rate'].eq(src).to_numpy()
    target=samples['dose rate'].eq(dst).to_numpy()
    level=samples.level.to_numpy()
    for j,seed in enumerate(previous.SEEDS):
        src_control=np.roll(np.flatnonzero(source&(level==0)),-j)
        dst_control=np.flatnonzero(target&(level==0))
        tr_control,va_control=src_control[:3],src_control[3:]
        inner,outer=levels[j],levels[(j+2)%len(levels)]
        train=[v for v in levels if v not in [inner,outer]]
        use=cpm[:,tr_control].mean(axis=1)>=1
        z=np.log2(1+cpm[use]).T
        baseline=z[tr_control].mean(axis=0)
        validation=z[va_control].mean(axis=0)
        scoring=z[dst_control].mean(axis=0)
        tr_x,tr_y=[],[]
        for v in train:
            values=z[source & (level==v)]-baseline
            tr_x.extend([feature(v)]*len(values))
            tr_y.extend(values)
        # Reuse the previous two-stage selector. Replicating the validation
        # vector keeps its mean unchanged and does not add validation units.
        queries=np.asarray([feature(k) for k in [inner,inner,outer,outer,*levels]])
        truth=np.asarray([z[source&(level==k)].mean(axis=0)-validation for k in [inner,inner,outer,outer]]
                         +[z[target&(level==k)].mean(axis=0)-scoring for k in levels])
        panels={key:genes[use].isin(names) for key,names in terms.items()}
        assert all(mask.sum()>=10 for mask in panels.values())
        stats={}
        for aop,title in [(False,'flat'),(True,'aop')]:
            parent,candidates=previous.fit_candidates(np.asarray(tr_x),np.asarray(tr_y),queries,panels,aop,seed)
            trace=[]
            updated=previous.select(parent,candidates,truth,panels,trace)
            stats.update({title+'_static':parent,title+'_update':updated})
            decisions.extend(dict(source=src,target=dst,seed=seed,arm=title,**entry) for entry in trace)
        stats['ridge']=candidates['ridge']
        stats['zero']=np.zeros_like(truth)
        for name,output in stats.items():
            measured=previous.metrics(output[4:],truth[4:],panels)
            for i,v in enumerate(levels):
                rows.append(dict(source=src,target=dst,seed=seed,condition=v,arm=name,
                                 **{metric:float(values[i]) for metric,values in measured.items()}))
        details.append(dict(source=src,target=dst,seed=seed,train=train,inner=inner,outer=outer,
            train_sham=samples.geo.iloc[tr_control].tolist(),valid_sham=samples.geo.iloc[va_control].tolist(),
            test_sham=samples.geo.iloc[dst_control].tolist(),genes=int(use.sum())))
    print('Stratum transfer completed:',src,'to',dst,flush=True)

# This dataset does not contain jointly observed direct endpoints for a KER.
# The integrated training gate must therefore leave that penalty inactive.
missing=torch.full((2,),float('nan'))
ker=float(directional_ker_loss(missing,missing,missing,missing,torch.zeros(2,dtype=torch.bool)))
assert ker==0.0
frame=pd.DataFrame(rows)
assert len(frame)==360 and np.isfinite(frame.select_dtypes('number')).all().all()
frame.to_csv(root/'预测逐条件.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(decisions).to_csv(root/'预测选型轨迹.csv',index=False,encoding='utf-8-sig')
metrics=['panel_mae','transcript_mae','pcc','e2f','ros']
per=frame.groupby(['source','target','arm'])[metrics].mean().reset_index()
means=per.groupby('arm')[metrics].mean().to_dict(orient='index')
result={'model':'conditional VAE with grouped expression heads and fixed two-stage selector',
        'source':'GSE120805','ker_direct_eligible':0,'ker_loss':ker,
        'overall':means,'directions':per.to_dict(orient='records'),'splits':details}
(root/'prediction_recheck.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(means,indent=2),flush=True)


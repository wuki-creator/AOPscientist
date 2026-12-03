"""Sensitivity with exactly two sham libraries on both sides of every comparison."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
import lens_analysis as L

# Observed conditions, filter, model, fold and sample sizes are fixed. Only the sham identities differ.
rows=[]
for rate in L.rates:
    idx=(L.samples['dose rate']==rate).to_numpy()
    sham=L.expr.iloc[idx & L.control].to_numpy()
    groups=list(combinations(range(len(sham)),2))
    centers={g:sham[list(g)].mean(0) for g in groups}
    means=np.stack([L.expr.iloc[idx & (L.samples.level==v).values].mean().to_numpy() for v in L.levels])
    t=np.log1p(L.levels);design=np.column_stack([t,t*t])
    for g,center in centers.items():
        train=means-center
        for j in range(len(t)):
            take=np.arange(len(t))!=j
            pred=design[j] @ np.linalg.lstsq(design[take],train[take],rcond=None)[0]
            for h,baseline in centers.items():
                if h!=g and set(h)&set(g):continue
                truth=means[j]-baseline
                for arm,output in [('regression',pred),('train_mean',train[take].mean(0)),('zero',np.zeros_like(pred))]:
                    rows.append(dict(rate=rate,level=L.levels[j],train=str(g),test=str(h),overlap='shared' if h==g else 'disjoint',arm=arm,
                                     mae=np.abs(output-truth).mean(),pcc=np.corrcoef(output,truth)[0,1] if arm!='zero' else None))
df=pd.DataFrame(rows)
df.to_csv(L.root/'matched_shams.csv',index=False)
stats=df.groupby(['overlap','arm'])[['mae','pcc']].mean().reset_index()
stats.to_csv(L.root/'matched_sham_summary.csv',index=False)
print(stats.to_string(index=False))


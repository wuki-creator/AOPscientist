"""Post hoc sensitivity to sharing a sham baseline. All disjoint 2/3 partitions."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
import lens_analysis as L

rows=[]
for rate in L.rates:
    idx=(L.samples['dose rate']==rate).to_numpy()
    sham=L.expr.iloc[L.control & idx].to_numpy()
    means=np.stack([L.expr.iloc[idx & (L.samples.level==v).values].mean().to_numpy() for v in L.levels])
    design=np.column_stack([np.log1p(L.levels),np.log1p(L.levels)**2])
    for group in combinations(range(5),2):
        tr=list(group);te=sorted(set(range(5))-set(tr))
        train=means-sham[tr].mean(axis=0)
        truth=means-sham[te].mean(axis=0)
        for j in range(len(L.levels)):
            use=np.arange(len(L.levels))!=j
            fit=np.linalg.lstsq(design[use],train[use],rcond=None)[0]
            for arm,y in [('regression',design[j]@fit),('train_mean',train[use].mean(0)),('zero',np.zeros(train.shape[1]))]:
                row={'rate':rate,'partition':'-'.join(map(str,tr)),'held_level':L.levels[j],'model':arm,'mae':np.abs(truth[j]-y).mean(),
                     'pcc':np.corrcoef(truth[j],y)[0,1] if arm!='zero' else None}
                rows.append(row)
df=pd.DataFrame(rows);df.to_csv(L.root/'sham_sensitivity.csv',index=False)
result=json.loads(df.groupby('model')[['mae','pcc']].mean().to_json(orient='index'))
(L.root/'sham_sensitivity.json').write_text(json.dumps(result,indent=2));print(result)


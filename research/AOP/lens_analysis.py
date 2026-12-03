"""A population-expression response baseline for a single prespecified lens question."""
from pathlib import Path
import csv,gzip,json,re
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
ev=root/'evidence'
def parse_samples():
    with gzip.open(ev/'series.txt.gz','rt') as f:
        rows=list(csv.reader(f,delimiter='\t'))
    meta={row[0]:row[1:] for row in rows if row}
    attrs=[row[1:] for row in rows if row and row[0]=='!Sample_characteristics_ch1']
    samples=pd.DataFrame({'sample':meta['!Sample_description'],'geo':meta['!Sample_geo_accession'],'title':meta['!Sample_title']})
    for values in attrs:
        key=values[0].split(': ',1)[0]
        samples[key]=[v.split(': ',1)[1] for v in values]
    samples['level']=samples['dose'].map(lambda x:0. if x=='control' else float(x.split()[0]))
    return samples
samples=parse_samples()
raw=pd.read_csv(ev/'counts.txt.gz',sep='\t',index_col=0)
assert not raw.index.has_duplicates and not samples['sample'].duplicated().any() and set(samples['sample'])==set(raw.columns)
raw=raw.loc[:,samples['sample']]
assert (raw.values>=0).all() and (raw.values==np.floor(raw.values)).all()
cpm=raw.div(raw.sum(axis=0),axis=1)*1e6
control=samples['level'].to_numpy()==0
keep=cpm.loc[:,control].mean(axis=1)>=1
expr=np.log2(1+cpm.loc[keep]).T
assert np.isfinite(expr.to_numpy()).all()
hg=pd.read_csv(ev/'hgnc.tsv',sep='\t',usecols=['symbol','ensembl_gene_id'],dtype=str).dropna().drop_duplicates('symbol',keep=False)
symbols=hg.set_index('symbol')['ensembl_gene_id'].to_dict()
sets={f[0]:f[2:] for line in (ev/'hallmark.gmt').read_text().splitlines() if (f:=line.split('\t'))}
panels={'cycling':'HALLMARK_E2F_TARGETS','oxidative':'HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY'}
masks={k:expr.columns.isin([symbols.get(g) for g in sets[name]]) for k,name in panels.items()}
assert all(m.sum()>10 for m in masks.values())
levels=np.array(sorted(set(samples.level)-{0.}))
rates=sorted(set(samples['dose rate']))
records=[]
for rate in rates:
    rate_mask=(samples['dose rate']==rate).values
    ctrl=expr.iloc[control & rate_mask].mean().to_numpy()
    observed=np.stack([expr.iloc[rate_mask & (samples.level==x).values].mean().to_numpy()-ctrl for x in levels])
    t=np.log1p(levels)
    features=np.column_stack([t,t*t])
    for i,level in enumerate(levels):
        train=np.arange(len(levels))!=i
        fit=np.linalg.lstsq(features[train],observed[train],rcond=None)[0]
        predictions={'regression':features[i]@fit,'train_mean':observed[train].mean(axis=0),'zero':np.zeros_like(ctrl)}
        for arm,pred in predictions.items():
            truth=observed[i]
            rec=dict(rate=rate,level=level,model=arm,n=int((rate_mask & (samples.level==level).values).sum()),mae=float(np.abs(pred-truth).mean()),
                     pcc=float(np.corrcoef(pred,truth)[0,1]) if pred.std()>0 else None,
                     fold='both rates at held level')
            for key,mask in masks.items():
                rec[key+'_obs']=float(truth[mask].mean());rec[key+'_pred']=float(pred[mask].mean())
                rec[key+'_ae']=abs(rec[key+'_obs']-rec[key+'_pred'])
            records.append(rec)
df=pd.DataFrame(records)
df.to_csv(root/'heldout_predictions.csv',index=False)
samples.to_csv(root/'sample_routes.csv',index=False)
summary=df.groupby('model')[['mae','pcc','cycling_ae','oxidative_ae']].mean()
result={'libraries':len(samples),'controls':int(control.sum()),'conditions':len(rates)*len(levels),'genes_input':len(raw),'genes_scored':int(keep.sum()),
'panel_sizes':{k:[int(mask.sum()),len(sets[panels[k]])] for k,mask in masks.items()},'means':json.loads(summary.to_json(orient='index')),
'observed':{},'sensitivity':{}}
for key in masks:
    sub=df[df.model=='regression']
    result['observed'][key]={'range':[sub[key+'_obs'].min(),sub[key+'_obs'].max()],'above_control':int((sub[key+'_obs']>0).sum())}
    result['sensitivity'][key]=sub.groupby('rate')[[key+'_obs',key+'_pred']].mean().round(5).to_dict()
result['wins_vs_zero']=int((df[df.model=='regression'].mae.to_numpy()<df[df.model=='zero'].mae.to_numpy()).sum())
(root/'lens_results.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))


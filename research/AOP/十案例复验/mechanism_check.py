"""Rank fixed transcript programs in a human cohort and compare to a mouse cohort."""
from pathlib import Path
import csv
import json
from math import isfinite,log2
from statistics import median
from collections import defaultdict
from openpyxl import load_workbook
import os

folder=Path(__file__).resolve().parent
base=folder.parent
names={
    'E2F':'HALLMARK_E2F_TARGETS',
    'ROS':'HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY',
    'EMT':'HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION',
    'TGFβ':'HALLMARK_TGF_BETA_SIGNALING',
    'Inflammation':'HALLMARK_INFLAMMATORY_RESPONSE',
}
def read(study):
    file=folder/'public_inputs'/f'{study}.xlsx'
    if study=='GSE186716' and os.getenv('GEO_HUMAN_ANALYSIS_INPUT'):
        file=Path(os.environ['GEO_HUMAN_ANALYSIS_INPUT'])
    with file.open('rb') as handle:
        book=load_workbook(handle,read_only=True,data_only=True)
        table=book['All Present Genes'].values
        header=list(next(table))
        gene,fdr=(header.index(v) for v in ('SYMBOL','FDR'))
        logfc='logFC' in header
        effect=header.index('logFC' if logfc else 'Fold_Change')
        values=defaultdict(list)
        for row in table:
            sym=str(row[gene] or '').strip().upper()
            if not sym:continue
            try:
                fc=float(row[effect])
                q=float(row[fdr])
            except (ValueError,TypeError):continue
            if not isfinite(fc) or not isfinite(q):continue
            if not logfc:
                assert abs(fc)>=1
                fc=(1 if fc>=0 else -1)*log2(abs(fc))
            values[sym].append((fc,q))
        return {sym:v[0] for sym,v in values.items() if len(v)==1}

def describe(values):
    effects=[v[0] for v in values]
    return dict(n=len(effects),median_log2fc=median(effects),up=sum(x>0 for x in effects)/len(effects),
                significant=sum(q<.05 for _,q in values),
                significant_up=sum(q<.05 and fc>0 for fc,q in values),
                significant_down=sum(q<.05 and fc<0 for fc,q in values))

inputs={s:read(s) for s in ['GSE186716','GSE267060']}
gmt={r[0]:set(r[2:]) for line in (base/'evidence/hallmark.gmt').read_text().splitlines() if (r:=line.split('\t'))}
report=[]
for name,panel in names.items():
    genes=gmt[panel]
    common=sorted(genes.intersection(*inputs.values()))
    row=dict(panel=name,panel_size=len(genes),common_symbols=len(common))
    for key,d in inputs.items():
        overlap=sorted(genes&d.keys())
        row[key]=describe([d[g] for g in overlap])
        row[key+'_common']=describe([d[g] for g in common])
    a,b=inputs.values()
    row['common_direction_agreement']=sum((a[g][0]>0)==(b[g][0]>0) for g in common)/len(common)
    report.append(row)
report.sort(key=lambda row:(-row['GSE186716']['up'],-abs(row['GSE186716']['median_log2fc'])))
(folder/'mechanism_check.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
with (folder/'签名复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['panel','cohort','n','median_log2fc','up','FDR_lt_0.05','FDR_lt_0.05_up','FDR_lt_0.05_down'])
    for row in report:
        for cohort in inputs:
            w.writerow([row['panel'],cohort,*row[cohort].values()])
print([(x['panel'],x['GSE186716'],x['GSE267060'],x['common_direction_agreement']) for x in report],flush=True)


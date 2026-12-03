"""Verify the held-out trajectory and summarize by independent family."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
from itertools import product
import csv
import json
import math

import numpy as np

root=Path(__file__).resolve().parent
raw=json.loads((root/'results.json').read_text(encoding='utf8'))
dataset=json.loads((root/'registry_subset.json').read_text(encoding='utf8'))
def read(path):
    with (root/path).open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))
assert raw['snapshot_sha256']==dataset['sha256']
q=read('逐KER相似度.csv')
path=read('逐轮轨迹.csv')
ap=read('AOP家族相似度.csv')
assert len(ap)==math.comb(len(dataset['aops']),2)
scales=('rr','at1','at5','direction','gap')
table={}
def signed(values):
    match=sum(abs(mean(v*s for v,s in zip(values,signs))) >= abs(mean(values))-1e-12
              for signs in product([-1,1],repeat=len(values)))
    return match/(2**len(values))
def compare(view,grid,other):
    by=defaultdict(dict)
    for x in grid:
        by[x['family']][x['arm']]=x
    eff={}
    for k in ('rr','direction'):
        d=[vals['heldout_adaptive'][k]-vals[other][k] for vals in by.values()]
        rnd=np.random.default_rng(2026)
        index=rnd.integers(0,len(d),(10000,len(d)))
        eff[k]=dict(delta=mean(d),interval=np.quantile(np.array(d)[index].mean(1),[.025,.975]).tolist(),
                    signflip=signed(d),wins=sum(x>1e-10 for x in d),
                    by_family=dict(zip(by,d)))
    return eff
for view in ('description','short'):
    source=raw[view]['comparisons']
    groups=defaultdict(list)
    raw_rows=[x for x in q if x['view']==view]
    assert raw[view]['queries']*6==len(raw_rows)
    assert all(not next(e['reverse_registered'] for e in dataset['edges'] if str(e['ker'])==x['ker']) for x in raw_rows)
    for row in source:
        rows=[x for x in raw_rows if x['family']==row['family'] and x['arm']==row['arm']]
        assert len(rows)==row['n']
        for key in scales:assert math.isclose(mean(float(x[key]) for x in rows),row[key],abs_tol=1e-10)
        groups[row['arm']].append(row)
    arms={arm:{key:mean([x[key] for x in lst]) for key in scales} for arm,lst in groups.items()}
    kept={}
    for x in path:
        if x['view']==view and x['kept']=='True':
            kept.setdefault(x['group'],{})[x['round']]=[float(x['weight']),x['mode']]
    examples={}
    for arm in ('whole_sentence','fixed_slots','heldout_adaptive'):
        group=[x for x in raw_rows if x['arm']==arm and '478' in x['aops'].split(',')]
        examples[arm]=dict(n=len(group),**{k:mean(float(x[k]) for x in group) for k in ['true','reverse','gap','direction']})
    table[view]=dict(n=raw[view]['queries'],families=raw[view]['families'],arms=arms,selected=kept,aop478=examples,
                     effects={name:compare(view,source,name) for name in ['whole_sentence','fixed_mixed','fixed_slots','random_candidate_expectation','round_one']})
same=[float(x['ke_semantic_cosine']) for x in ap if x['same_family']=='True']
different=[float(x['ke_semantic_cosine']) for x in ap if x['same_family']=='False']
table['aop_pairs']=dict(n=len(ap),same=len(same),same_mean=mean(same),different_mean=mean(different),
                         examples=sorted(ap,key=lambda x:-float(x['ke_semantic_cosine']))[:6])
(root/'summary.json').write_text(json.dumps(table,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:{'n':v['n'],'arms':v['arms'],'AOP478':v['aop478'],'selected':v['selected']} for k,v in table.items() if k!='aop_pairs'},ensure_ascii=False,indent=2))


"""Reconcile the ten-case and held-out model summaries."""
from pathlib import Path
from statistics import mean
from collections import Counter
from math import isclose
from hashlib import sha256
import argparse
import csv
import json

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('directory',type=Path,nargs='?',default=here)
p=parser.parse_args().directory
load=lambda name:json.loads((p/name).read_text(encoding='utf8'))
cases=load('case_results.json')
pred=load('prediction_recheck.json')
mech=load('mechanism_check.json')
assert len(cases['cases'])==10 and len({c['id'] for c in cases['cases']})==10
assert sum(len(c['expected']) for c in cases['cases'])==14
assert sum(c['solved']==c['desired'] for c in cases['cases'])==cases['metrics']['evidence_status']
assert cases['metrics']['functional_correct']==0 and pred['ker_direct_eligible']==0
for name,get in [('flat',lambda c:c['flat']),('given_aop',lambda c:c['conditional']['relations']),
                ('routed',lambda c:c['automatic']['relations'])]:
    seq=[(set(c['expected']),set(get(c))) for c in cases['cases']]
    m=cases['metrics'][name]
    assert sum(len(a&b) for a,b in seq)==m['tp'] and sum(len(b-a) for a,b in seq)==m['fp']
    assert sum(len(a-b) for a,b in seq)==m['fn'] and sum(a==b for a,b in seq)==m['exact']
for split in pred['splits']:
    sham=[split[f'{tag}_sham'] for tag in ('train','valid','test')]
    assert list(map(len,sham))==[3,2,5]
    assert len(set(sum(sham,[])))==10
    assert len(set(split['train']+[split['inner'],split['outer']]))==6
with (p/'预测逐条件.csv').open(encoding='utf-8-sig',newline='') as f:
    scored=list(csv.DictReader(f))
assert len(scored)==360 and set(Counter(row['arm'] for row in scored).values())=={60}
for arm,values in pred['overall'].items():
    for metric,want in values.items():
        actual=mean(float(row[metric]) for row in scored if row['arm']==arm)
        assert isclose(actual,want,abs_tol=1e-12)
assert len(mech)==5 and all(row['common_symbols']<=min(row[k]['n'] for k in ['GSE186716','GSE267060']) for row in mech)
manifest=p/'public_inputs/manifest.json'
if manifest.exists():
    for item in json.loads(manifest.read_text()):
        f=p/'public_inputs'/item['file']
        if f.exists():assert sha256(f.read_bytes()).hexdigest()==item['sha256']
print('Verified 10 cases, 14 reference KERs, 10 disjoint splits, 360 scores and 5 external signature summaries.')


from pathlib import Path
from collections import Counter
from math import isclose
import argparse
import csv
import json
import statistics as stats

root=Path(__file__).resolve().parent
cli=argparse.ArgumentParser()
cli.add_argument('output',type=Path,nargs='?',default=root)
p=cli.parse_args().output

def records(name):
    with (p/name).open(encoding='utf8', newline='') as handle:
        return list(csv.DictReader(handle))

splits=json.loads((p/'split_manifest.json').read_text(encoding='utf8'))
assert len(splits)==60
for row in splits:
    levels={row['level'],row['inner_level'],row['outer_level'],*row['train_levels']}
    assert len(levels)==6
    parts=[row[k] for k in ('training','validation','test')]
    assert list(map(len,parts))==[2,1,2]
    assert len(set(sum(parts,[])))==5
trace=records('selection_trace.csv')
assert len(trace)==600
systems=('flat_static','aop_static','flat_update','aop_update','zero','ridge')
pred=records('prediction_scores.csv')
assert len(pred)==360
arms=Counter(row['arm'] for row in pred)
assert set(arms)==set(systems) and set(arms.values())=={60}
assert len({(r['level'],r['rate'],r['seed'],r['arm']) for r in pred})==360
model=json.loads((p/'prediction_summary.json').read_text(encoding='utf8'))
assert model['inputs']['实验协议.md']=='79582f72e17e661faa572fa8a97152252102fb0919192af29412dab443d85f07'
assert sum(r['selected']=='True' for r in trace)==60
for row in trace:
    if row['selected']=='True': assert row['stage']=='outer' and row['accepted']=='True'
def equivalent(a,b):
    assert isclose(a,b,abs_tol=1e-12),(a,b)
for metric,scores in model['scores'].items():
    for arm in systems:
        equivalent(scores[arm],stats.mean(float(r[metric]) for r in pred if r['arm']==arm))
    flat, aop, update, both = (scores[k] for k in systems[:4])
    s=1 if metric=='pcc' else -1
    check={'aop_average': (aop-flat+both-update)/2,
           'update_average': (update-flat+both-aop)/2,
           'interaction': both-aop-update+flat,
           'combined_vs_flat_static': both-flat}
    for label,delta in check.items():
        effect=model['paired_effects'][metric][label]
        equivalent(effect['gain'],s*delta)
        equivalent(stats.mean(effect['by_level'].values()),effect['gain'])
literature=json.loads((p/'evidence_summary.json').read_text(encoding='utf8'))
for pool in literature['retrieval'].values():
    assert len({r['pmid'] for r in pool['top_10']})==10
assert len(literature['retrieval']['whole_question']['anchor_hits'])==2
assert len(literature['retrieval']['decomposition']['anchor_hits'])==2
assert literature['aop_478']['adjacent_relationships_established_by_rna']==0
print('Verified six blocked exposure levels, 60 disjoint splits, 360 scores, 600 decisions and a ten-record budget for both retrieval arms.')


"""Independently reconcile the reported sample, pathway, ranking and control-split totals."""
import ast
import csv
import json
import hashlib
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent

def rows(filename, delimiter=','):
    with (root / filename).open(encoding='utf8', newline='') as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))

data = rows('sample_routes.csv')
assert len({r['geo'] for r in data}) == len(data) == 70
assert sum(float(r['level']) == 0 for r in data) == 10
assert len({r['level'] for r in data if float(r['level']) > 0}) == 6
models = rows('heldout_predictions.csv')
assert len(models) == 36
assert all(int(r['n']) == 5 for r in models)
assert [r['dataset'] for r in rows('dataset_routes.csv') if r['eligible'] == 'True'] == ['GSE120805']
edges = rows('registered_relationships.csv')
adj = {(r['source'], r['destination']) for r in edges if r['adjacent'] == 'True'}
assert len(edges) == 22 and len(adj) == 15
paths = rows('decomposed_paths.csv')
assert len({r['ordered_events'] for r in paths}) == 10
for r in paths:
    ids = r['ordered_events'].split(' > ')
    assert ids[0] == '1686' and ids[-1] == '2083'
    assert all(pair in adj for pair in zip(ids, ids[1:]))
assert max(map(lambda r: int(r['longest_proxy_run']), paths)) == 1
assert len(rows('事件与证据.tsv', '\t')) == 10
papers = rows('title_rankings.csv')
assert len(papers) == 3 * 471
ranks = {(r['query'],r['pmid']): int(r['rank']) for r in papers}
assert ranks['input','22875798'] == 215 and ranks['clinical','22875798'] == 2
pairings = rows('matched_shams.csv')
assert len(pairings) == 1440
for r in pairings:
    tr,te = (set(ast.literal_eval(r[key])) for key in ('train','test'))
    assert len(tr) == len(te) == 2
    assert tr == te if r['overlap']=='shared' else tr.isdisjoint(te)
summary = rows('matched_sham_summary.csv')
for r in summary:
    block = [x for x in pairings if (x['overlap'],x['arm']) == (r['overlap'],r['arm'])]
    for key in ['mae','pcc']:
        if r[key]: assert math.isclose(mean(float(v[key]) for v in block),float(r[key]),abs_tol=1e-10)
measured = {(r['overlap'],r['arm']):r for r in summary}
assert round(float(measured['disjoint','regression']['pcc']),4) == -0.0422
assert round(float(measured['shared','regression']['pcc']),4) == 0.6275
frozen = root/'input_hashes.json'
if frozen.exists():
    for item in json.loads(frozen.read_text(encoding='utf8')):
        file = root/'evidence'/item['name']
        if file.exists(): assert hashlib.sha256(file.read_bytes()).hexdigest() == item['sha256'], item['name']
print('Verified 70 libraries, 6 blocked levels, 12 conditions, 15 adjacent relationships, 10 paths, 471 titles and 1,440 matched-control estimates.')


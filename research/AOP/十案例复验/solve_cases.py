"""Scoped AOP retrieval, ordered graph decomposition, and evidence-aware solving."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import sys
import numpy as np

root=Path(__file__).resolve().parent
old=root.parent/'KER真实数据验证'
sys.path.insert(0,str(old))
from benchmark import vectors

data=json.loads((old/'registry_subset.json').read_text(encoding='utf-8'))
cases=json.loads((root/'cases.json').read_text(encoding='utf-8'))
events={int(k):v for k,v in data['events'].items()}
aops={int(k):v for k,v in data['aops'].items()}
edges=data['edges']
adj=defaultdict(list)
for e in edges:
    for usage in e['registry_usage']:
        if usage['adjacency']=='adjacent':adj[usage['aop']].append(e)
texts=set()
for aop in aops.values():
    texts.update(t for t in [aop['title'],aop['short']] if t)
for v in events.values():texts.update([v['canonical'],v['short']])
names=lambda e:f"{events[e['source']]['canonical']} leads to {events[e['target']]['canonical']}."
texts.update(names(e) for e in edges)
for case in cases:texts.update([case['prompt'],*case['slots']])
em=vectors(sorted(texts))
sim=lambda u,v:float(em[u]@em[v])

def candidates(scope):
    return {e[key] for e in adj[scope] for key in ['source','target']}

def registered_rank(query):
    scores={k:max(sim(query,t) for t in [a['title'],a['short']] if t) for k,a in aops.items()}
    return sorted(scores,key=lambda k:(-scores[k],k)),scores

def decompose(slots,scope):
    nodes=candidates(scope)
    bound=len(slots)-1
    assignments=[]
    for role in slots:
        val={node:max(sim(role,events[node][k]) for k in ['canonical','short']) for node in nodes}
        assignments.append(val)
    # Anchor each role before walking the graph. A missing valid edge yields
    # an abstention instead of substituting a low-similarity endpoint.
    chosen=tuple(max(v,key=lambda node:(v[node],-node)) for v in assignments)
    weights=[v[k] for v,k in zip(assignments,chosen)]
    directions={(x['source'],x['target']):x['ker'] for x in adj[scope]}
    steps=list(zip(chosen,chosen[1:]))
    if len(set(chosen))!=len(chosen) or not all(p in directions for p in steps):
        return dict(nodes=list(chosen),scores=weights,relations=[],reason='unresolved adjacency')
    path=[directions[p] for p in steps][:bound]
    return dict(nodes=list(chosen),scores=weights,relations=path,reason='registered adjacent chain')

def score(expected,predictions):
    a,b=set(expected),set(predictions)
    return dict(tp=len(a&b),fp=len(b-a),fn=len(a-b),exact=bool(a==b))

def evidence_status(case,found):
    if not found['relations']:
        return '无登记方向'
    if case['context']!='lens_irradiation':
        return '超出模型适用域'
    if any(i in (870,1392) for i in found['nodes']):
        return 'RNA代理'
    return '缺少功能实测'

output=[]
for case in cases:
    order,probs=registered_rank(case['prompt'])
    scope=case['aop']
    budget=len(case['slots'])-1
    baseline=sorted(adj[scope],key=lambda e:(-sim(case['prompt'],names(e)),e['ker']))[:budget]
    flat=[k['ker'] for k in baseline]
    conditional=decompose(case['slots'],scope)
    selected=decompose(case['slots'],order[0])
    status=evidence_status(case,conditional)
    output.append(dict(id=case['id'],query=case['prompt'],aop=scope,
        aop_rank=order.index(scope)+1,top_aop=order[0],aop_cosine=probs[scope],
        expected=case['expected'],flat=flat,conditional=conditional,automatic=selected,
        solved=status,desired=case['label'],functional_ker_solved=0))
for o in output:
    print(o['id'],o['top_aop'],o['aop_rank'],o['flat'],o['conditional']['relations'],
          o['automatic']['relations'],o['solved'],flush=True)
def summary(get):
    rows=[score(o['expected'],get(o)) for o in output]
    tp=sum(r['tp'] for r in rows)
    fp=sum(r['fp'] for r in rows)
    fn=sum(r['fn'] for r in rows)
    return dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn),exact=sum(r['exact'] for r in rows))
result=dict(cases=output,metrics={
    'flat':summary(lambda o:o['flat']),
    'given_aop':summary(lambda o:o['conditional']['relations']),
    'routed':summary(lambda o:o['automatic']['relations']),
    'aop_top1':sum(o['aop_rank']==1 for o in output),
    'aop_top3':sum(o['aop_rank']<=3 for o in output),
    'evidence_status':sum(o['solved']==o['desired'] for o in output),
    'functional_correct':sum(o['functional_ker_solved'] for o in output)})
(root/'case_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
with (root/'十案例结果.csv').open('w',encoding='utf-8-sig',newline='') as handle:
    fields=['id','query','aop','aop_rank','top_aop','gold_kers','flat_kers','scoped_kers','routed_kers',
            'solved','desired','functional_ker_solved']
    writer=csv.DictWriter(handle,fieldnames=fields)
    writer.writeheader()
    for o in output:
        writer.writerow({**{k:o[k] for k in fields if k in o},'gold_kers':o['expected'],'flat_kers':o['flat'],
            'scoped_kers':o['conditional']['relations'],'routed_kers':o['automatic']['relations']})
print(result['metrics'],flush=True)


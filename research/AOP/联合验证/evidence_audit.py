"""Equal-reading-budget retrieval and scope checks for the joint validation."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--aop-input',type=Path,default=root.parent)
cli.add_argument('--rsi-input',type=Path,default=root.parent.parent/'虚拟细胞RSI验证_20261203')
cli.add_argument('--out',type=Path,default=root)
args=cli.parse_args()

def rows(path):
    with path.open(encoding='utf8',newline='') as handle:
        return list(csv.DictReader(handle))

def by_round_robin(lists,budget):
    seen=set()
    result=[]
    for step in zip(*lists):
        for record in step:
            if record['pmid'] not in seen:
                result.append(record)
                seen.add(record['pmid'])
                if len(result)==budget: return result
    return result

def retrieval():
    literature=rows(args.aop_input/'title_rankings.csv')
    groups={key:[r for r in literature if r['query']==key] for key in ('input','cellular','clinical')}
    anchors={'28746371':'cell function','30395761':'training study','22875798':'clinical outcome'}
    budget=10
    policies={'whole_question':groups['input'][:budget],
              'decomposition':by_round_robin([groups['cellular'],groups['clinical']],budget)}
    return {key:dict(anchor_hits=[dict(pmid=r['pmid'],evidence=anchors[r['pmid']],rank=i+1)
                                 for i,r in enumerate(pool) if r['pmid'] in anchors],
                     top_10=[dict(rank=i+1,**{k:r[k] for k in ['pmid','title','query']})
                             for i,r in enumerate(pool)])
            for key,pool in policies.items()}

def previous_k562():
    base=rows(args.rsi_input/'paired.csv')
    recursive=rows(args.rsi_input/'recursive-paired.csv')
    result={}
    for table,name,contrast in [(base,'two_stage',('nested','static','ridge','inner','random')),
                                 (recursive,'three_round',('directed','static','ridge','round1','random'))]:
        subset={key:{r['anonymous_target']:float(r['delta_pcc']) for r in table if r['arm']==key}
                for key in contrast}
        assert len({frozenset(v) for v in subset.values()})==1
        result[name]=dict(independent_targets=len(subset[contrast[0]]),
                          delta_pcc={key:mean(vals.values()) for key,vals in subset.items()})
    return result

graph=json.loads((args.aop_input/'question_results.json').read_text(encoding='utf8'))
paths=rows(args.aop_input/'decomposed_paths.csv')
out={'aop_478':dict(paths=graph['paths'],intermediate_events=graph['event_count']-2,
                    adjacent_relationships=graph['adjacent'],proxy_events=len(graph['proxy_nodes']),
                    longest_proxy_run=graph['max_consecutive'],
                    adjacent_relationships_established_by_rna=max(int(r['directly_tested_edges_by_RNA']) for r in paths)),
     'retrieval':retrieval(),'prior_k562':previous_k562()}
(args.out/'evidence_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
print({key:v['anchor_hits'] for key,v in out['retrieval'].items()})


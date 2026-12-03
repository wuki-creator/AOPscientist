"""Semantic and directional ranking on real, versioned Wiki KERs."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from transformers import AutoModel, AutoTokenizer

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'minilm'
MODEL_REF='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
WEIGHTS=(.25,.50,1.)
MODES=('always_lexical','small_margin','wide_margin')
torch.set_num_threads(2)

def normalize_rows(x):
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def vectors(texts):
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModel.from_pretrained(MODEL,local_files_only=True).eval()
    blocks=[]
    with torch.inference_mode():
        for offset in range(0,len(texts),32):
            pack=tokenizer(texts[offset:offset+32],return_tensors='pt',truncation=True,padding=True,max_length=144)
            seq=model(**pack).last_hidden_state
            mask=pack['attention_mask'][:,:,None]
            blocks.append(((seq*mask).sum(1)/mask.sum(1).clamp(min=1)).numpy())
    return dict(zip(texts,normalize_rows(np.concatenate(blocks)).astype(np.float64)))

def make_records(data):
    candidates={}
    owners={}
    edge_info={}
    for e in data['edges']:
        pair=(e['source'],e['target'])
        owners.setdefault(frozenset(pair),set()).update(u['family'] for u in e['registry_usage'])
        candidates.setdefault(pair,{'pair':pair,'kers':[]})['kers'].append(e['ker'])
        edge_info.setdefault(pair,[]).append(e)
        if not e['reverse_registered'] and pair[0]!=pair[1]:
            candidates.setdefault(pair[::-1],{'pair':pair[::-1],'kers':[]})
    queries=[]
    for pair,entries in sorted(edge_info.items()):
        families=owners[frozenset(pair)]
        if len(families)!=1 or pair[0]==pair[1] or any(e['reverse_registered'] for e in entries):
            continue
        valid=[(e,u) for e in entries for u in e['registry_usage'] if u['adjacency']=='adjacent']
        if valid:
            queries.append(dict(pair=pair,family=next(iter(families)),ker=min(e['ker'] for e,u in valid),
                                aops=sorted(set(u['aop'] for e,u in valid))))
    return list(candidates.values()),queries

def calculate(data,candidates,queries,embedding,view):
    ev={int(k):v for k,v in data['events'].items()}
    q=[rec for rec in queries if all(ev[id][view] for id in rec['pair'])]
    names=lambda pair,field:tuple(ev[k][field] for k in pair)
    doc_names=[names(c['pair'],'canonical') for c in candidates]
    qry_names=[names(r['pair'],view) for r in q]
    qtexts=[f'Which change can precede {b}? Consider {a} as the proposed earlier event.' for a,b in qry_names]
    dtexts=[f'{a} leads to {b}.' for a,b in doc_names]
    em=lambda terms:np.stack([embedding[t] for t in terms])
    qu,qd=map(em,zip(*qry_names))
    cu,cd=map(em,zip(*doc_names))
    full=em(qtexts)@em(dtexts).T
    direct=(qu@cu.T+qd@cd.T)/2
    tfidf=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,dtype=np.float64)
    tfidf.fit(list(itertools.chain.from_iterable(doc_names)))
    lex=lambda terms:tfidf.transform(terms)
    lqu,lqd=map(lex,zip(*qry_names))
    lcu,lcd=map(lex,zip(*doc_names))
    word=((lqu@lcu.T+lqd@lcd.T)*.5).toarray()
    return q,full,direct,word

def evaluate(score,true,reverse):
    row=np.arange(len(true))
    s=score[row,true]
    r=score[row,reverse]
    rr=1/(1+(score>s[:,None]+1e-8).sum(axis=1)+.5*((np.abs(score-s[:,None])<=1e-8).sum(axis=1)-1))
    directional=np.where(s>r+1e-8,1.,np.where(s<r-1e-8,0.,.5))
    return dict(rr=rr,at1=(rr==1).astype(float),at5=(rr>=.2).astype(float),direction=directional,
                gap=s-r,true=s,reverse=r)

def metric_on(result,groups,field):
    return float(np.mean([result[field][ix].mean() for ix in groups]))

def select_view(q,full,direct,word,candidates):
    identities={c['pair']:i for i,c in enumerate(candidates)}
    pairs=[r['pair'] for r in q]
    true=np.asarray([identities[p] for p in pairs])
    reverse=np.asarray([identities[p[::-1]] for p in pairs])
    mapping={f:np.asarray([i for i,x in enumerate(q) if x['family']==f]) for f in sorted({r['family'] for r in q})}
    whole=evaluate(full,true,reverse)
    policy={}
    for w in WEIGHTS:
        parent=(1-w)*full+w*direct
        ordered=np.sort(parent,axis=1)
        margin=ordered[:,-1]-ordered[:,-2]
        policy[w,'slots']=(evaluate(parent,true,reverse),np.zeros(len(q),dtype=bool))
        for mode in MODES:
            use=np.ones(len(q),dtype=bool) if mode=='always_lexical' else margin<(.015 if mode=='small_margin' else .04)
            child=np.where(use[:,None],.65*parent+.35*word,parent)
            policy[w,mode]=(evaluate(child,true,reverse),use)
    trace, records, comparisons=[],[],[]
    def evaluate_dev(candidate,parent,groups):
        mrr=metric_on(candidate,groups,'rr')
        direction=metric_on(candidate,groups,'direction')
        valid=mrr>metric_on(parent,groups,'rr')+.001 and direction>=metric_on(parent,groups,'direction')-1e-12
        return mrr,direction,valid
    for family,test in mapping.items():
        dev=[ids for f,ids in mapping.items() if f!=family]
        assert all(q[i]['pair'] not in {q[j]['pair'] for j in test} for ids in dev for i in ids)
        actions=[]
        choices=[]
        for w in WEIGHTS:
            key=(w,'slots')
            m,d,pass_=evaluate_dev(policy[key][0],whole,dev)
            actions.append(dict(group=family,round=1,weight=w,mode='slots',dev_mrr=m,dev_direction=d,eligible=pass_))
            if pass_:choices.append((m,d,key))
        selected=max(choices)[2] if choices else None
        round1=selected
        for a in actions:a['kept']=selected==(a['weight'],a['mode'])
        if selected is not None:
            w,_=selected
            proposals=[]
            for mode in MODES:
                key=(w,mode)
                m,d,pass_=evaluate_dev(policy[key][0],policy[round1][0],dev)
                actions.append(dict(group=family,round=2,weight=w,mode=mode,dev_mrr=m,dev_direction=d,eligible=pass_))
                if pass_:proposals.append((m,d,key))
            if proposals:selected=max(proposals)[2]
            for a in actions[-3:]:a['kept']=selected==(a['weight'],a['mode'])
        trace.extend(actions)
        def out(key):return policy[key][0] if key else whole
        route=np.zeros(len(q),dtype=bool) if selected is None else policy[selected][1]
        # The random schedule starts from the same three directions and may keep its
        # selection or use any of the same three second-round policies, uniformly.
        random={k:np.mean([pair[0][k] for pair in policy.values()],axis=0) for k in whole}
        arms=dict(whole_sentence=whole,fixed_mixed=out((.5,'slots')),fixed_slots=out((1.,'slots')),
                  round_one=out(round1),heldout_adaptive=out(selected),random_candidate_expectation=random)
        for arm,results in arms.items():
            metrics={k:float(results[k][test].mean()) for k in ('rr','at1','at5','direction','gap')}
            comparisons.append(dict(family=family,arm=arm,n=len(test),**metrics))
            for i in test:
                records.append(dict(ker=q[i]['ker'],source=q[i]['pair'][0],target=q[i]['pair'][1],
                    aops=','.join(map(str,q[i]['aops'])),family=family,arm=arm,view='',
                    **{k:float(v[i]) for k,v in results.items()},
                    uses_lexical=bool(route[i]) if arm=='heldout_adaptive' else False))
    return dict(families=list(mapping),queries=len(q),comparisons=comparisons),records,trace

def aop_similarity(data,embedding):
    aops={int(k):v for k,v in data['aops'].items()}
    edges={k:{(e['source'],e['target']) for e in data['edges'] if any(x['aop']==k for x in e['registry_usage'])} for k in aops}
    nodes={k:{n for e in pairs for n in e} for k,pairs in edges.items()}
    ev=data['events']
    ids=sorted(aops)
    vectors=normalize_rows(np.stack([np.mean([embedding[ev[str(n)]['canonical']] for n in nodes[k]],axis=0) for k in ids]))
    jaccard=lambda a,b:len(a&b)/len(a|b)
    return [dict(aop_a=ids[i],aop_b=ids[j],same_family=aops[ids[i]]['family']==aops[ids[j]]['family'],
        ke_semantic_cosine=float(vectors[i]@vectors[j]),ke_jaccard=jaccard(nodes[ids[i]],nodes[ids[j]]),
        ker_jaccard=jaccard(edges[ids[i]],edges[ids[j]])) for i,j in itertools.combinations(range(len(ids)),2)]

def csv_out(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    data=json.loads((ROOT/'registry_subset.json').read_text(encoding='utf-8'))
    candidates,queries=make_records(data)
    ev=data['events']
    labels=lambda pair,field:tuple(ev[str(n)][field] for n in pair)
    texts=set()
    for c in candidates:
        a,b=labels(c['pair'],'canonical')
        texts.update((a,b,f'{a} leads to {b}.'))
    for q in queries:
        for field in ('description','short'):
            a,b=labels(q['pair'],field)
            if a and b:texts.update((a,b,f'Which change can precede {b}? Consider {a} as the proposed earlier event.'))
    embedding=vectors(sorted(texts))
    results=dict(model_ref=MODEL_REF,weights_sha256=hashlib.sha256((MODEL/'model.safetensors').read_bytes()).hexdigest(),
                 snapshot_sha256=data['sha256'],candidate_count=len(candidates),
                 registered_candidate_count=sum(bool(c['kers']) for c in candidates),unambiguous_adjacent=len(queries))
    all_scores,all_traces=[],[]
    for view in ('description','short'):
        result,records,trace=select_view(*calculate(data,candidates,queries,embedding,view),candidates)
        results[view]=result
        all_scores.extend(dict(row,view=view) for row in records)
        all_traces.extend(dict(view=view,**row) for row in trace)
        print(view,result['queries'],result['families'],flush=True)
    csv_out('逐KER相似度.csv',all_scores)
    csv_out('逐轮轨迹.csv',all_traces)
    csv_out('AOP家族相似度.csv',aop_similarity(data,embedding))
    (ROOT/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
if __name__=='__main__':
    main()


"""Resolve the curated question and account for every registered branch and route."""
import csv,html,json,re
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

root=Path(__file__).resolve().parent
ev=root/'evidence'
text=(ev/'aop478.html').read_text(encoding='utf8')
events={int(k):html.unescape(v).strip() for k,v in re.findall(r'href="/events/(\d+)">([^<]+)</a>',text)}
aliases={v.lower().strip():k for k,v in events.items()}
aliases.update({'energy deposition':1686,'modified proteins':2081,'cataracts':2083})
edges=[];outgoing=defaultdict(list)
for row in re.findall(r'<tr\b[^>]*>.*?</tr>',text,re.S):
    m=re.search(r'href="/relationships/(\d+)">([^<]+)</a>',row)
    if not m:continue
    name=html.unescape(m[2]);source,dest=[aliases[x.strip().lower()] for x in name.split(' leads to ')]
    adjacent='non-adjacent' not in row.lower()
    edges.append({'ker':int(m[1]),'source':source,'destination':dest,'adjacent':adjacent})
    if adjacent:outgoing[source].append(dest)
paths=[]
def visit(prefix):
    last=prefix[-1]
    if last==2083:
        paths.append(prefix)
        return
    for node in outgoing[last]:
        assert node not in prefix
        visit(prefix+[node])
visit([1686])
def longest(mask):
    best=run=0
    for yes in mask:
        run=run+1 if yes else 0;best=max(best,run)
    return best
mapped={870:'E2F target transcripts',1392:'ROS-response transcripts'}
def table(name,rows):
    with (root/name).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
table('registered_relationships.csv',edges)
rows=[{'ordered_events':' > '.join(map(str,path)),'rna_proxies':sum(k in mapped for k in path),
       'longest_proxy_run':longest(k in mapped for k in path),'directly_tested_edges_by_RNA':0} for path in paths]
table('decomposed_paths.csv',rows)
data=[
 ('GSE120805','human','lens epithelium','irradiation','RNA','matched controls'),
 ('GSE295383','human','lens epithelium','surgery history','RNA','observational controls'),
 ('GSE267060','mouse','lens epithelium','surgery','RNA','matched controls'),
 ('Replogle K562','human','K562','CRISPRi','RNA','matched controls')]
fields=['species','tissue','perturbation','modality','contrast']
required=('human','lens epithelium','irradiation','RNA','matched controls')
routes=[]
for ident,*tags in data:
    bad=[k for k,x,y in zip(fields,tags,required) if x!=y]
    routes.append(dict(dataset=ident,eligible=not bad,mismatches=', '.join(bad),**dict(zip(fields,tags))))
table('dataset_routes.csv',routes)
papers=json.loads((ev/'titles.json').read_text())['papers']
questions={
 'input':'Which events linking ionizing radiation to cataract can a virtual cell test in human lens epithelial cells?',
 'cellular':'How do human lens epithelial cells respond to ionizing radiation?',
 'clinical':'Is radiation exposure associated with cataract surgery incidence in humans?'}
fit=TfidfVectorizer(lowercase=True,strip_accents='unicode',stop_words='english',ngram_range=(1,2))
vec=fit.fit_transform([html.unescape(p['title']) for p in papers])
ranking=[]
for key,q in questions.items():
    scores=(vec@fit.transform([q]).T).toarray().ravel()
    order=sorted(range(len(papers)),key=lambda i:(-scores[i],papers[i]['pmid']))
    for pos,i in enumerate(order,1):
        ranking.append({'query':key,'rank':pos,'similarity':round(float(scores[i]),6),**papers[i]})
table('title_rankings.csv',ranking)
res={'event_count':len(events),'all_edges':len(edges),'adjacent':sum(e['adjacent'] for e in edges),'paths':len(paths),
     'max_proxy_per_path':max(r['rna_proxies'] for r in rows),'max_consecutive':max(r['longest_proxy_run'] for r in rows),
     'proxy_nodes':mapped,'events':events,'questions':questions,'papers':len(papers),'ranks':[v for v in ranking if v['pmid'] in ('30395761','22875798') or 'Ionizing radiation response of primary normal human lens' in v['title']],
     'top':{k:next(v for v in ranking if v['query']==k) for k in questions}}
(root/'question_results.json').write_text(json.dumps(res,indent=2))
print({k:v for k,v in res.items() if k not in ('events','questions','ranks','top')})
print([(v['query'],v['rank'],v['pmid']) for v in res['ranks']])


"""Search the publication-date update separately from the frozen historical title analysis."""
from pathlib import Path
import json
import time
import html
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

root=Path(__file__).resolve().parent
ev=root/'evidence'
q='("lens epithelial"[tiab] OR cataract*[ti]) AND (irradiation[tiab] OR "ionizing radiation"[tiab] OR "radiation dose"[tiab]) AND ("2026/01/01"[dp] : "2026/12/03"[dp])'
url='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
def get(method, **args):
    for attempt in range(3):
        try:
            r=requests.get(url+method+'.fcgi',params=dict(db='pubmed',retmode='json',**args),timeout=24)
            r.raise_for_status()
            return r.json()
        except (ValueError,requests.RequestException):
            if attempt==2: raise
            time.sleep(1)
def update():
    hits=get('esearch',term=q,retmax=5000)['esearchresult']
    ids=hits['idlist']
    assert int(hits['count'])==len(ids)
    papers=[]
    for i in range(0,len(ids),100):
        time.sleep(.4)
        block=get('esummary',id=','.join(ids[i:i+100]))['result']
        for uid in block['uids']:
            item=block[uid]
            papers.append(dict(pmid=uid,title=item['title'],date=item['pubdate'],journal=item['fulljournalname']))
    return {'query':q,'papers':papers}
dest=ev/'titles_update.json'
if not dest.exists():
    dest.write_text(json.dumps(update(),ensure_ascii=False,indent=2),encoding='utf8')
papers=json.loads(dest.read_text(encoding='utf8'))['papers']
base=json.loads((ev/'titles.json').read_text(encoding='utf8'))['papers']
model=TfidfVectorizer(strip_accents='unicode',stop_words='english',ngram_range=(1,2))
model.fit([html.unescape(x['title']) for x in base])
qs=json.loads((root/'question_results.json').read_text())['questions']
out={}
if papers:
    vectors=model.transform([html.unescape(x['title']) for x in papers])
    for name,query in qs.items():
        scores=(vectors@model.transform([query]).T).toarray().ravel()
        order=sorted(range(len(papers)),key=lambda i:(-scores[i],papers[i]['pmid']))
        out[name]=[dict(rank=j+1,cosine=round(float(scores[i]),6),**papers[i]) for j,i in enumerate(order)]
(root/'literature_update.json').write_text(json.dumps(dict(count=len(papers),rankings=out),ensure_ascii=False,indent=2),encoding='utf8')
print('records:',len(papers))
for name,group in out.items():
    print(name,[(r['pmid'],r['title']) for r in group[:3]])


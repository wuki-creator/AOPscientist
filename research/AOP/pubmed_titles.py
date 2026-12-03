"""Retrieve a dated title pool. PMID is the unit of deduplication."""
import json,time
from pathlib import Path
import requests
base=Path(__file__).resolve().parent/'evidence'
query='("lens epithelial"[tiab] OR cataract*[ti]) AND (irradiation[tiab] OR "ionizing radiation"[tiab] OR "radiation dose"[tiab]) AND ("1900/01/01"[dp] : "2025/12/31"[dp])'
def get(method,args):
 url='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'+method+'.fcgi'
 for attempt in range(3):
  try:
   resp=requests.get(url,params=dict(db='pubmed',retmode='json',**args),timeout=22);resp.raise_for_status()
   return resp.json()
  except (requests.RequestException,ValueError):
   if attempt==2:raise
   time.sleep(2)
hits=get('esearch',dict(term=query,retmax=5000))['esearchresult']
ids=hits['idlist']
assert len(ids)==int(hits['count'])
papers=[]
for k in range(0,len(ids),100):
 time.sleep(.4)
 rec=get('esummary',dict(id=','.join(ids[k:k+100])))['result']
 for uid in rec['uids']:
  v=rec[uid]
  if v.get('title'):papers.append(dict(pmid=uid,title=v['title'],year=v.get('pubdate','')[:4]))
(base/'titles.json').write_text(json.dumps(dict(source='PubMed E-utilities',query=query,hitCount=len(ids),papers=papers),indent=1),encoding='utf8')
print(len(papers))


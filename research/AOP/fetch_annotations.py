from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,requests
base=Path(__file__).resolve().parent/'evidence'
sources={
 'hallmark.gmt':'https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/h.all.v2024.1.Hs.symbols.gmt',
 'hgnc.tsv':'https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt',
}
parser=argparse.ArgumentParser()
parser.add_argument('--missing-only',action='store_true',help='Keep archived source versions already present')
options=parser.parse_args()
base.mkdir(exist_ok=True)
def download(item):
 name,url=item
 path=base/name
 if not (options.missing_only and path.is_file()):
  r=requests.get(url,timeout=100);r.raise_for_status()
  path.write_bytes(r.content)
 return {'name':name,'url':url,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
with ThreadPoolExecutor(3) as e: meta=list(e.map(download,sources.items()))
(base/'annotation-sources.json').write_text(json.dumps(meta,indent=2))


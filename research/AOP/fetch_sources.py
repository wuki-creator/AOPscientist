"""Fetch public source records for the worked cataract question."""
from pathlib import Path
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import requests

root = Path(__file__).resolve().parent / "evidence"
geo = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120805/"
sources = {
    "counts.txt.gz": geo+"suppl/GSE120805_2016HLECountTable.txt.gz",
    "series.txt.gz": geo+"matrix/GSE120805_series_matrix.txt.gz",
    "aop478.html": "https://aopwiki.org/aops/478",
}
def get(item):
    name, url = item
    resp = requests.get(url, timeout=90)
    resp.raise_for_status()
    data=resp.content
    if name.endswith('.gz') and data[:2]!=b'\x1f\x8b': raise ValueError(name)
    (root/name).write_bytes(data)
    return {"name":name,"url":url,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        manifest=list(pool.map(get,sources.items()))
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))


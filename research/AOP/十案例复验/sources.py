from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import requests

root=Path(__file__).resolve().parent
ev=root/'public_inputs'
ev.mkdir(exist_ok=True)
files={
 'GSE186716.xlsx':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186716/suppl/GSE186716_HPS1_Capsule_24vs0H_Pairwise_Exact_Test_Differential_Expression.xlsx',
 'GSE267060.xlsx':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE267nnn/GSE267060/suppl/GSE267060_DEGs-0vs72hr.xlsx',
}
def get(item):
    name,url=item
    path=ev/name
    if not path.exists():
        tmp=path.with_suffix('.part')
        with requests.get(url,stream=True,timeout=(18,80)) as response:
            response.raise_for_status()
            with tmp.open('wb') as out:
                for chunk in response.iter_content(256*1024):
                    out.write(chunk)
        with tmp.open('rb') as handle:
            assert handle.read(4)==b'PK\x03\x04',name
        tmp.replace(path)
    return dict(file=name,url=url,sha256=sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as e:
        manifest=list(e.map(get,files.items()))
    (ev/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(manifest,flush=True)


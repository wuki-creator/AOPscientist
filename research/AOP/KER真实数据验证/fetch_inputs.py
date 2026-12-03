from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json
import requests

root=Path(__file__).resolve().parent
release='aop-wiki-xml-2026-10-01.gz'
commit='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
weights=['config.json','model.safetensors','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt']
base='https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/'+commit+'/'
files={root/release:'https://aopwiki.org/downloads/'+release,**{root/'minilm'/name:base+name for name in weights}}
def fetch(item):
    dest,url=item
    if not dest.is_file() or dest.stat().st_size==0:
        dest.parent.mkdir(exist_ok=True)
        partial=dest.with_suffix(dest.suffix+'.part')
        with requests.get(url,stream=True,timeout=(15,90)) as r:
            r.raise_for_status()
            with partial.open('wb') as f:
                for block in r.iter_content(256*1024):
                    f.write(block)
        partial.replace(dest)
    return {'file':dest.relative_to(root).as_posix(),'source':url,'sha256':sha256(dest.read_bytes()).hexdigest()}
if __name__=='__main__':
    lock=root/'source_manifest.json'
    with ThreadPoolExecutor(max_workers=4) as worker:
        value=list(worker.map(fetch,files.items()))
    if lock.exists():
        assert value==json.loads(lock.read_text(encoding='utf-8')), 'Input checksum mismatch'
    else:
        lock.write_text(json.dumps(value,indent=2),encoding='utf-8')
    print('verified',len(value),'inputs')


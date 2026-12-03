"""Extract registered edges and blinded query views from the frozen AOP-Wiki XML."""
from collections import defaultdict
from html import unescape
from pathlib import Path
import xml.etree.ElementTree as ET
import gzip
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
XML = ROOT/'aop-wiki-xml-2026-10-01.gz'
NS = {'a':'http://www.aopkb.org/aop-xml'}
FAMILIES={
    'energy_response': [470,478,482,483],
    'thyroid_development': [8,54,156,157],
    'skin_sensitisation': [40],
    'cardiac_bioenergetics': [479],
    'liver_fibrosis': [38,144],
    'fish_reproduction': [23,30],
}
def value(node,path):
    return ' '.join((node.findtext(path,default='',namespaces=NS) or '').split())

def text(fragment):
    return ' '.join(unescape(re.sub(r'<[^>]*>',' ',fragment)).split())

def description(raw,title,short):
    clean=text(raw)
    for token in sorted({title,short},key=len,reverse=True):
        if len(token)>=4:
            clean=re.sub(r'(?<!\w)'+re.escape(token)+r'(?!\w)',' ',clean,flags=re.IGNORECASE)
    snippet=' '.join(clean.split()[:44])
    return snippet if len(snippet.split())>=9 else ''

def main():
    with gzip.open(XML) as handle:
        root=ET.parse(handle).getroot()
    vendor=root.find('a:vendor-specific',NS)
    def crosswalk(kind):
        return {el.attrib['id']:int(el.attrib['aop-wiki-id'])
                for el in vendor.findall(f'a:{kind}-reference',NS)}
    aid,kid,rid=(crosswalk(kind) for kind in ('aop','key-event','key-event-relationship'))
    wanted={i:family for family,ls in FAMILIES.items() for i in ls}
    aops={}
    link_usage=defaultdict(list)
    for aop in root.findall('a:aop',NS):
        id=aid[aop.attrib['id']]
        if id not in wanted:continue
        aops[id]=dict(id=id,family=wanted[id],title=value(aop,'a:title'),short=value(aop,'a:short-name'))
        for link in aop.findall('a:key-event-relationships/a:relationship',NS):
            link_usage[link.attrib['id']].append(dict(aop=id,family=wanted[id],
                adjacency=value(link,'a:adjacency'),published_weight=value(link,'a:evidence')))
    assert set(aops)==set(wanted)
    global_pairs=set()
    edges=[]
    for row in root.findall('a:key-event-relationship',NS):
        a=value(row,'a:title/a:upstream-id')
        b=value(row,'a:title/a:downstream-id')
        if not (a in kid and b in kid):continue
        a,b=kid[a],kid[b]
        global_pairs.add((a,b))
        if row.attrib['id'] not in link_usage:continue
        id=rid[row.attrib['id']]
        edges.append(dict(ker=id,source=a,target=b,registry_usage=link_usage[row.attrib['id']]))
    for edge in edges:
        edge['reverse_registered']=(edge['target'],edge['source']) in global_pairs
    needed={e[k] for e in edges for k in ['source','target']}
    events={}
    for node in root.findall('a:key-event',NS):
        id=kid[node.attrib['id']]
        if id not in needed:continue
        canonical=value(node,'a:title')
        short=value(node,'a:short-name') or canonical
        assert canonical
        events[id]=dict(id=id,canonical=canonical,short=short,level=value(node,'a:biological-organization-level'),
                        description=description(value(node,'a:description'),canonical,short))
    assert needed==set(events)
    data=dict(release='2026-10-01',database_version=vendor.attrib.get('version'),
              source='https://aopwiki.org/downloads/aop-wiki-xml-2026-10-01.gz',
              sha256=hashlib.sha256(XML.read_bytes()).hexdigest(),family_ids=FAMILIES,
              aops=aops,events=events,edges=sorted(edges,key=lambda e:e['ker']))
    (ROOT/'registry_subset.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print('AOPs',len(aops),'events',len(events),'KERs',len(edges))
    for k,a in aops.items():
        print(k,a['family'],sum(any(u['aop']==k for u in e['registry_usage']) for e in edges),a['title'])
if __name__=='__main__':
    main()


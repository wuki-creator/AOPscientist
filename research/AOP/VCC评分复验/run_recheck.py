from pathlib import Path
from argparse import ArgumentParser
from datetime import datetime,timezone
from hashlib import sha256
import json

from evaluate_vcc import build_bundle,evaluate,METRICS

script_root=Path(__file__).resolve().parent
parser=ArgumentParser(description='Re-run candidate selection and held-out evaluation with CellEval2.')
parser.add_argument('--experiment',type=Path,default=script_root)
root=parser.parse_args().experiment.resolve()
pred=root/'predictions'
out=root/'cell_eval_results'
out.mkdir(exist_ok=True)
data=json.loads((root/'prediction_manifest.json').read_text(encoding='utf-8'))
cases={'dev':['static','adapter','adapter_half','mean','mean_half','ridge','ridge_half'],
       'test':['static','zero','mean','ridge']}
protocol=script_root/('评分复验协议.md' if root==script_root else '刺激状态敏感性方案.md')
record={'dataset':data,'arms':{},'protocol_sha256':sha256(protocol.read_bytes()).hexdigest(),
        'started_utc':datetime.now(timezone.utc).isoformat(),'notes':[]}

def save():
    (out/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
for stage,candidates in cases.items():
    print('Scoring',stage,'with official vcc2026 preset',flush=True)
    material=pred/stage
    local=out/stage
    local.mkdir(exist_ok=True)
    bundle=local/'bundle'
    reference=material/'real.h5ad'
    try:
        if not (bundle/'manifest.json').is_file():
            build_bundle(reference,material/'scale_baseline.h5ad',bundle)
    except (SystemExit,ValueError) as error:
        record['notes'].append(dict(stage=stage,bundle_error=str(error)))
        print('Local replicate anchors unavailable:',error,flush=True)
        bundle=None
    if stage=='test':
        picked=record['chosen']
        candidates=list(dict.fromkeys([*candidates,picked]))
    group={}
    record['arms'][stage]=group
    for key in candidates:
        run=local/key
        outcome=evaluate(reference,material/f'{key}.h5ad',run,bundle=bundle)
        group[key]=outcome
        print(stage,key,outcome['raw'],outcome.get('local_vcc_score'),flush=True)
        save()
    if stage=='dev':
        if any(d['local_vcc_score'] is None for d in group.values()):
            record['chosen']='static'
            record['notes'].append(dict(stage=stage,selection='parent retained because complete official six-metric scale unavailable'))
        else:
            k=max(sorted(group),key=lambda name:group[name]['local_vcc_score'])
            record['chosen']=k if group[k]['local_vcc_score']>group['static']['local_vcc_score'] else 'static'
        print('Locked before reading test outcomes:',record['chosen'],flush=True)
        save()
record['finished_utc']=datetime.now(timezone.utc).isoformat()
save()


"""Default virtual-cell evaluator backed by the official Arc CellEval2 CLI API."""
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
import csv
import json
import math

from cell_eval2.cli import main as cell_eval_main

ENGINE='0.22.0'
METRICS=(
    'pds_cosine',
    'expr_mse_unbiased_capped_norm',
    'de_wilcoxon_lfc_nmae',
    'de_wilcoxon_direction_fidelity_yield_raw',
    'de_wilcoxon_direction_reach_raw',
    'de_wilcoxon_sig_jaccard',
)
FLAGS=['--preset','vcc2026','--pert-col','target','--set','device=cpu','--set','num_threads=2','--set','gather_threads=2']

def verify_version():
    installed=version('cell-eval2')
    if installed!=ENGINE:
        raise RuntimeError(f'Requires pinned cell-eval2 {ENGINE}; installed {installed}')

def table(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))

def require(path):
    p=Path(path)
    if p.suffix.lower()!='.h5ad' or not p.is_file():
        raise ValueError(f'Expected a single-cell count AnnData (.h5ad): {p}')
    return str(p.resolve())

def finite(value):
    if value in ('', None):
        return None
    parsed=float(value)
    return parsed if math.isfinite(parsed) else None

def build_bundle(real, scale_prediction, dest):
    verify_version()
    dest=Path(dest).resolve()
    cell_eval_main(['prep-real-bundle','--real',require(real),'--baseline',require(scale_prediction),
                    '-o',str(dest),'--anchor-base-seed','0','--anchor-splits','5',*FLAGS])

def evaluate(real, prediction, dest, bundle=None):
    verify_version()
    dest=Path(dest).resolve()
    if dest.exists() and not dest.is_dir():
        raise ValueError(f'Expected a directory: {dest}')
    dest.mkdir(parents=True,exist_ok=True)
    cell_eval_main(['run','-ap',require(prediction),'-ar',require(real),'-o',str(dest),*FLAGS])
    raw=[row for row in table(dest/'agg_results.csv') if row.get('statistic')=='mean']
    if len(raw)!=1:
        raise ValueError('Scorer output has no unique mean-aggregate row')
    values={key:finite(raw[0][key]) for key in METRICS}
    missing=[key for key,value in values.items() if value is None]
    outcome={'engine':'cell-eval2','engine_version':ENGINE,'preset':'vcc2026',
             'raw':values,'local_vcc_score':None}
    if missing:
        outcome['score_status']='undefined_raw_metrics'
        outcome['missing_metrics']=missing
    elif bundle is None:
        outcome['score_status']='missing_reference_bundle'
    else:
        try:
            cell_eval_main(['score','--user-agg',str(dest/'agg_results.csv'),
                            '--real-bundle',str(Path(bundle).resolve()),'-o',str(dest/'normalized_scores.csv')])
            score=table(dest/'normalized_scores.csv')
            replicate={x['metric']:finite(x.get('from_replicate')) for x in score if x['metric'] in METRICS}
            missing=[key for key in METRICS if replicate.get(key) is None]
            outcome['scaled']=replicate
            if missing:
                outcome['score_status']='undefined_normalized_metrics'
                outcome['missing_metrics']=missing
            else:
                outcome['local_vcc_score']=math.fsum(replicate.values())/len(METRICS)
                outcome['score_status']='scored_with_local_references'
                outcome['official_avg_score_exposed']=any(x['metric']=='avg_score' and finite(x.get('from_replicate')) is not None for x in score)
        except (SystemExit, ValueError) as error:
            outcome['score_status']='reference_bundle_rejected'
            outcome['score_error']=str(error)
    (dest/'virtual_cell_evaluation.json').write_text(json.dumps(outcome,indent=2),encoding='utf-8')
    return outcome

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--real',required=True)
    p.add_argument('--prediction',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--bundle')
    args=p.parse_args()
    print(json.dumps(evaluate(args.real,args.prediction,args.out,args.bundle),indent=2))


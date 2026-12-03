"""Audit distinct registry cases and the single exploratory hypothesis against dated evidence."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
prior = root.parent / '十案例复验'
cases = json.loads((prior/'case_results.json').read_text(encoding='utf-8'))['cases']
programs = {r['panel']: r for r in json.loads((prior/'mechanism_check.json').read_text(encoding='utf-8'))}
assert len(cases)==len({r['id'] for r in cases})
matches = sum(r['automatic']['relations']==r['expected'] for r in cases)
edges = [k for r in cases for k in r['expected']]
candidate = {
    'id':'lens-remodeling-after-oxidative-response',
    'hypothesis':'Epithelial remodeling persists after the early oxidative transcriptional response wanes in the same lens injury model.',
    'origin':'Post hoc comparison of two published studies',
    'unseen_at_cutoff':None,
    'preregistered_before_evidence':False,
    'direct_discriminating_test':None,
    'independent_replication_of_exact_claim':None,
    'novelty_review':'Related ROS, inflammation and EMT studies exist. An exhaustive, blinded prior-art decision for the temporal claim is unavailable.',
    'literature':['https://pmc.ncbi.nlm.nih.gov/articles/PMC9136680/',
                  'https://pmc.ncbi.nlm.nih.gov/articles/PMC1602265/'],
    'profiles':{k:{source:programs[k][source]['median_log2fc'] for source in ['GSE186716','GSE267060']} for k in ['ROS','EMT']},
    'functional_status':'unadjudicated'
}
gate = ['unseen_at_cutoff','preregistered_before_evidence','direct_discriminating_test','independent_replication_of_exact_claim']
admitted = int(all(candidate[k] is True for k in gate))
adjudicated = int(candidate['functional_status'] in ('confirmed','refuted'))
result = {
    'registry_questions':len(cases),'registry_exact':matches,
    'reference_ker_occurrences':len(edges),'distinct_reference_kers':len(set(edges)),
    'functional_kers_solved':sum(r['functional_ker_solved'] for r in cases),
    'exploratory_candidates':1,'confirmed':admitted,'independently_adjudicated':adjudicated,
    'certificate_yield_per_exploratory_candidate':admitted,
    'precision_among_adjudicated':admitted/adjudicated if adjudicated else None,
    'prospective_unseen_question_yield':None,'candidate':candidate,
}
(root/'mechanism-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('Registry', matches, '/',len(cases), 'KER occurrences',len(edges),'distinct',len(set(edges)),'confirmed',admitted,'adjudicated',adjudicated)

"""Retrospective, replicate-separated distillation test on public GSE92872."""
from pathlib import Path
import hashlib
import json
import sys

import h5py
import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parent
VCC = ROOT.parent / 'VCC评分复验'
sys.path.insert(0, str(ROOT.parent.parent / '虚拟细胞RSI验证_20261203'))
sys.path.insert(0, str(VCC))
from prepare import normalized
from evaluate import train
from recompute_vcc import CTRL, compute, reference, scale
from promotion import assess

SEEDS = (13, 42, 73)
WEIGHTS = (0., .25, .5, .75, 1.)

def decode(field):
    cat = field['categories'].asstr()[:]
    return np.array([cat[k] if k >= 0 else '' for k in field['codes'][:]])

def data():
    path = VCC / 'DatlingerBock2017.h5ad'
    assert hashlib.md5(path.read_bytes()).hexdigest() == 'c797d8e0320afcc0cc2a94e94805b142'
    with h5py.File(path) as f:
        x = f['X']
        mat = sparse.csr_matrix((x['data'][:], x['indices'][:], x['indptr'][:]), shape=x.attrs['shape'])
        obs = f['obs']
        labels = np.where(decode(obs['perturbation'])=='control', CTRL, decode(obs['target']))
        return mat, labels, decode(obs['perturbation_2']), decode(obs['replicate']), f['var/gene_symbol'].asstr()[:]

def rowmean(x):
    return np.asarray(x.mean(axis=0)).ravel()

def teacher_loo(x, y):
    result = []
    for i in range(len(x)):
        rest = np.arange(len(x)) != i
        avg = x[rest].mean(axis=0)
        sd = np.maximum(x[rest].std(axis=0), 1e-5)
        design = (x[rest]-avg)/sd
        response = y[rest]-y[rest].mean(axis=0)
        penalty = len(design)/32
        coef = np.linalg.solve(design.T@design+penalty*np.eye(x.shape[1]), design.T@response)
        result.append(y[rest].mean(axis=0) + (x[i]-avg)/sd@coef)
    return np.asarray(result)

def simulate(pred, names, template):
    groups = {CTRL: template[:100].astype(float)}
    for target, effect in zip(names, pred):
        seed = int(hashlib.sha256(target.encode()).hexdigest()[:8],16)
        rng = np.random.default_rng(seed)
        source = template[rng.integers(0,len(template),64)]
        weights = source*np.exp(np.clip(effect,-2,2))
        probs = weights/weights.sum(axis=1,keepdims=True)
        groups[target] = np.array([rng.multinomial(int(depth),p) for depth,p in zip(source.sum(axis=1),probs)],float)
    return groups

def run(state, shared):
    mat, labels, states, batch, genes = shared
    logmat = normalized(mat)
    manifest = VCC / ('stimulated' if state=='stimulated' else '') / 'prediction_manifest.json'
    old = json.loads(manifest.read_text(encoding='utf-8'))
    tr, val, test = old['train_targets'], old['splits'][0]['targets'], old['splits'][1]['targets']
    missing = [t for t in tr if any(not np.any((states==state)&(batch==r)&(labels==t)) for r in ('1','2'))]
    tr = [t for t in tr if t not in missing]
    assert not(set(tr)&set(val) or set(tr)&set(test) or set(val)&set(test))
    targets = tr+val+test
    def rows(reps, label):
        mask = (states==state)&np.isin(batch,reps)&(labels==label)
        if not np.any(mask):
            raise ValueError(f'Empty group in {state}: {reps}/{label}')
        return mask
    control = logmat[rows(['1'],CTRL)]
    mu = rowmean(control)
    variance = rowmean(control.power(2)) - mu**2
    symbols, counts = np.unique(genes, return_counts=True)
    unique = (genes!='')&np.isin(genes,symbols[counts==1])
    eligible = np.flatnonzero(unique&(variance>0))
    top = eligible[np.argsort(-variance[eligible],kind='stable')[:512]]
    ids = np.array([np.flatnonzero((genes==t)&unique).item() for t in targets])
    axis = np.unique(np.r_[top,ids])
    panel = genes[axis]
    controls = (control[:,top].toarray()-mu[top])/np.sqrt(variance[top])
    U,_,_ = randomized_svd(controls,n_components=32,random_state=17)
    x = np.asarray((control[:,ids].T@U-mu[ids,None]*U.sum(0))/np.sqrt(len(U)*np.maximum(variance[ids,None],1e-8)))
    def effects(reps, selected):
        baseline = rowmean(logmat[rows(reps,CTRL)][:,axis])
        return np.asarray([rowmean(logmat[rows(reps,t)][:,axis])-baseline for t in selected])
    y1,y2 = effects(['1'],tr),effects(['2'],tr)
    teacher = teacher_loo(x[:len(tr)],y2)
    train_rows = np.arange(len(tr))
    def fit(y):
        full = np.zeros((len(targets),len(axis)), dtype=np.float32)
        full[train_rows] = y
        return np.mean([train(x,full,train_rows,seed)[0] for seed in SEEDS],axis=0)
    def errors(pred,truth,names):
        return np.array([np.mean((a[panel!=t]-b[panel!=t])**2) for a,b,t in zip(pred,truth,names)],float)
    predictions = {str(w):fit((1-w)*y1+w*teacher) for w in WEIGHTS}
    dev_y = effects(['3'],val)
    vi = np.arange(len(tr),len(tr)+len(val))
    dev = {w:errors(predictions[str(w)][vi],dev_y,val).mean() for w in WEIGHTS}
    best = min(WEIGHTS,key=lambda w:(dev[w],w))
    rng = np.random.default_rng(947)
    perm = rng.permutation(len(tr))
    predictions['shuffled'] = fit((1-best)*y1+best*teacher[perm])
    predictions['direct_pool'] = fit((y1+y2)/2)
    predictions['duplicate'] = fit((y1+y1)/2)
    assert np.array_equal(predictions['0.0'],predictions['duplicate'])
    # Frozen before evaluating the historical test targets.
    ti = np.arange(len(tr)+len(val),len(targets))
    test_reps = old['groups']['test_replicates']
    test_y = effects(test_reps,test)
    selected = {'parent':'0.0','augmented':str(best),'duplicate':'duplicate','shuffled':'shuffled','direct_pool':'direct_pool'}
    test_errors = {key:errors(predictions[arm][ti],test_y,test).tolist() for key,arm in selected.items()}
    # Evaluate the training labels against replicate 3 of the same training targets.
    inspect_y = effects(['3'],tr)
    ex,ez = y1-inspect_y, teacher-inspect_y
    moment = lambda v: float(np.mean([a[panel!=t].mean() for t,a in zip(tr,v)]))
    V,M,C = moment(ex*ex), moment(ez*ez), moment(ex*ez)
    blend_err = moment(((1-best)*ex+best*ez)**2)
    expected = (1-best)**2*V+best**2*M+2*best*(1-best)*C
    assert np.isclose(blend_err, expected,rtol=1e-6)
    def count_group(reps, target):
        arr = mat[rows(reps,target)][:,axis].toarray().astype(float)
        return arr[arr.sum(axis=1)>0]
    template = count_group(['1'],CTRL)
    cell_eval = {}
    for split,names,indices,reps in [('dev',val,vi,['3']),('test',test,ti,test_reps)]:
        observed = {t:count_group(reps,t) for t in [CTRL,*names]}
        rounded = np.rint(np.mean([observed[t].mean(0) for t in names],axis=0))
        baseline = {CTRL:template[:100],**{t:np.repeat(rounded[None,:],64,axis=0) for t in names}}
        b,details = compute(baseline,observed,panel)
        r,_ = reference(observed,panel)
        arms = {}
        for name,w in [('parent',0.),('augmented',best)]:
            pred = simulate(predictions[str(w)][indices],names,template)
            raw,_ = compute(pred,observed,panel)
            arms[name] = dict(raw=raw,**scale(raw,b,r))
        cell_eval[split] = dict(arms=arms,real_de={row['perturbation']:row['observed_de'] for row in details})
    np.savez_compressed(ROOT/f'{state}-predictions.npz',targets=targets,genes=panel.astype(str),**predictions)
    return dict(state=state,train_targets=tr,missing_training_targets=missing,validation_targets=val,test_targets=test,
                readouts=len(axis),dev_mse=dev,selected_weight=best,seeds=SEEDS,
                test_mse={k:float(np.mean(v)) for k,v in test_errors.items()},per_target_mse=test_errors,
                label_moments=dict(V=V,M=M,C=C,blended=blend_err),cell_eval=cell_eval,
                admission=assess(cell_eval['dev']['arms']['parent']['combined'],
                                 cell_eval['dev']['arms']['augmented']['combined']))

if __name__=='__main__':
    source=data()
    outputs=[run(state,source) for state in ('unstimulated','stimulated')]
    result=dict(protocol_sha256=hashlib.sha256((ROOT/'复验设计.md').read_bytes()).hexdigest(),experiments=outputs)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    for e in outputs:
        print(e['state'],e['selected_weight'],e['test_mse'])

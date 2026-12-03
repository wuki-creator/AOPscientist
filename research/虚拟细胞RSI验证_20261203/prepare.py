"""Generate control-only features and matched pseudobulk responses from the locked scPerturb file."""
import hashlib, json, sys
from pathlib import Path

import h5py
import numpy as np
import scipy
import sklearn
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def checksum(path):
    h=hashlib.md5()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def normalized(x):
    x=sparse.csr_matrix(x,dtype=np.float32)
    x.eliminate_zeros()
    if not np.isfinite(x.data).all() or np.any(x.data<0) or np.any(np.abs(x.data-np.round(x.data))>1e-4):
        raise ValueError('Expected raw nonnegative counts. Verify X before proceeding.')
    lib=np.asarray(x.sum(axis=1)).ravel()
    if np.any(lib<=0):
        raise ValueError('Empty library')
    x=x.multiply((1e4/lib)[:,None]).tocsr()
    np.log1p(x.data,out=x.data)
    return x


def main(path):
    digest=checksum(path)
    assert digest=='d8cba17576d1a8afc0f7d71b79cad0f7'
    a=h5py.File(path,'r')
    X=a['X']
    n_obs,n_vars=X.shape
    symbols=a['var/gene_name'].asstr()[:]
    valid_genes={v:i for i,v in enumerate(symbols) if v}
    label_col='perturbation'
    group=a['obs'][label_col]
    codes=group['codes'][:]
    assert np.all(codes>=0)
    labels=group['categories'].asstr()[:][codes]
    target_names, target=np.unique(labels,return_inverse=True)
    isctrl=np.array([v.lower() in ('control','non-targeting','nontargeting','non-targeting control','ntc') for v in labels])
    batch_col='batch'
    batches,batch=np.unique(a['obs/batch'][:],return_inverse=True)
    ctrl=[]
    chunksize=X.chunks[0]
    for i in range(0,n_obs,chunksize):
        mask=isctrl[i:i+chunksize]
        if mask.any():
            ctrl.append(normalized(X[i:i+chunksize][mask]))
    if not ctrl: raise ValueError('No identifiable controls')
    ctrl=sparse.vstack(ctrl).tocsr()
    mean=np.asarray(ctrl.mean(axis=0)).ravel()
    var=np.asarray(ctrl.power(2).mean(axis=0)).ravel()-mean**2
    top=np.argsort(-var,kind='stable')[:512]
    xx=ctrl[:,top].toarray()-mean[top]
    xx/=np.sqrt(np.maximum(var[top],1e-8))
    u,_,_=randomized_svd(xx,32,random_state=17)
    # Center and scale each gene using controls, then project onto shared control PCs.
    emb=(ctrl.T @ u - mean[:,None]*u.sum(axis=0))/np.sqrt(np.maximum(var[:,None],1e-8))
    emb/=np.sqrt(ctrl.shape[0])
    count=np.zeros(len(target_names),dtype=int)
    delta=np.zeros((len(target_names),len(top)),dtype=np.float64)
    cmean=np.zeros((len(batches),len(top)))
    ctrl_batch=batch[isctrl]
    for b in np.unique(ctrl_batch):
        cmean[b]=np.asarray(ctrl[ctrl_batch==b][:,top].mean(axis=0)).ravel()
    hascontrol=np.bincount(ctrl_batch,minlength=len(batches))>0
    for i in range(0,n_obs,chunksize):
        b=batch[i:i+chunksize]; ids=target[i:i+chunksize]
        take=hascontrol[b] & ~isctrl[i:i+chunksize]
        if not take.any():continue
        values=normalized(X[i:i+chunksize][take])[:,top].toarray()-cmean[b[take]]
        np.add.at(delta,ids[take],values)
        np.add.at(count,ids[take],1)
    use=[i for i,name in enumerate(target_names) if count[i]>=20 and name in valid_genes and var[valid_genes[name]]>1e-8 and np.linalg.norm(emb[valid_genes[name]])>1e-7]
    if len(use)<100: raise ValueError('Too few matching target symbols: '+str((target_names[:8],symbols[:8])))
    selected=target_names[use]
    keys=[hashlib.sha256(('rsi-k562-v1|'+name).encode()).hexdigest() for name in selected]
    y=delta[use]/count[use,None]
    cis=np.array([np.where(symbols[top]==n)[0][0] if n in symbols[top] else -1 for n in selected])
    np.savez_compressed('benchmark.npz',ids=keys,x=emb[[valid_genes[n] for n in selected]].astype('f'),y=y.astype('f'),cis=cis,n=count[use])
    meta=dict(original_cells=n_obs,original_genes=n_vars,controls=int(isctrl.sum()),eligible_targets=len(use),eligible_cells=int(count[use].sum()),readouts=len(top),batch_col=batch_col,matched_control_batches=int(hascontrol.sum()),batches=len(batches),all_targets=len(target_names),excluded_unmatched_cells=int((~hascontrol[batch]).sum()),md5=digest,label_column=label_col,marker_names_exported=False)
    meta['preprocessing_versions']={'h5py':h5py.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}
    Path('source.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))


"""Fit the project virtual-cell model and emit scorer-ready held-out count files."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import json
import re
import sys

import h5py
import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

root=Path(__file__).resolve().parent
cli=ArgumentParser()
cli.add_argument('--state',choices=['unstimulated','stimulated'],default='unstimulated')
args=cli.parse_args()
experiment=root if args.state=='unstimulated' else root/'stimulated'
experiment.mkdir(exist_ok=True)
sys.path.insert(0,str(root.parent.parent/'虚拟细胞RSI验证_20261203'))
from evaluate import train
from prepare import normalized

control='non-targeting'
src=root/'DatlingerBock2017.h5ad'
output=experiment/'predictions'
output.mkdir(exist_ok=True)
assert hashlib.md5(src.read_bytes()).hexdigest()=='c797d8e0320afcc0cc2a94e94805b142'
def categorical(g):
    categories=g['categories'].asstr()[:]
    codes=g['codes'][:]
    return np.asarray([categories[n] if n>=0 else '' for n in codes])
with h5py.File(src) as a:
    obs=a['obs']
    original=categorical(obs['perturbation'])
    state=categorical(obs['perturbation_2'])
    batch=categorical(obs['replicate'])
    labels=categorical(obs['target'])
    labels=np.where(original=='control',control,labels)
    names=a['var/gene_symbol'].asstr()[:]
    mat=a['X']
    X=sparse.csr_matrix((mat['data'][:],mat['indices'][:],mat['indptr'][:]),shape=tuple(mat.attrs['shape']))
assert np.all(X.data>=0) and np.all(X.data==np.rint(X.data))
assert all(name in ['1','2','3','4','5','6'] for name in batch)
assert np.all(batch[state=='unstimulated']!='6')
test_replicates=['4','5'] if args.state=='unstimulated' else ['4','5','6']
dev=(state==args.state)&np.isin(batch,['1','2','3'])
test=(state==args.state)&np.isin(batch,test_replicates)
assert not (test&dev).any()
unique,n=np.unique(names,return_counts=True)
gene_index={name:int(np.flatnonzero(names==name)[0]) for name in set(labels[dev])|set(labels[test]) if name not in ['',control] and name in unique[n==1]}
eligible=[t for t in gene_index if (dev&(labels==t)).sum()>=16 and (test&(labels==t)).sum()>=16]
hashkey=lambda t:hashlib.sha256(('vcc2026-jurkat-holdout-v1|'+t).encode()).hexdigest()
targets=np.asarray(sorted(eligible,key=hashkey))
test_n=len(targets)//3
val_n=max(3,(len(targets)-test_n)//4)
test_targets, val_targets, train_targets=np.split(targets,[test_n,test_n+val_n])
assert min(len(test_targets),len(val_targets),len(train_targets))>=3
train_idx=np.arange(test_n+val_n,len(targets))
rng=np.random.default_rng(641)
c=rng.permutation(np.flatnonzero(dev&(labels==control)))
template_idx,dev_score_idx=np.split(c,[len(c)*2//3])
test_score_idx=np.flatnonzero(test&(labels==control))
norm=normalized(X)
ctrl=norm[template_idx]
ctrl_mean=np.asarray(ctrl.mean(0)).ravel()
ctrl_var=np.asarray(ctrl.power(2).mean(0)).ravel()-ctrl_mean**2
uni=np.isin(names,unique[n==1]) & (names!='')
candidates=np.flatnonzero(uni & np.isfinite(ctrl_var) & (ctrl_var>0))
top=candidates[np.argsort(-ctrl_var[candidates],kind='stable')[:512]]
genes=np.asarray(sorted(set(top)|{gene_index[t] for t in targets}))
panel=names[genes]
dense=ctrl[:,top].toarray()-ctrl_mean[top]
dense/=np.sqrt(np.maximum(ctrl_var[top],1e-8))
U,_,_=randomized_svd(dense,n_components=32,random_state=17)
sd=np.sqrt(np.maximum(ctrl_var,1e-8))
emb=(ctrl.T@U-ctrl_mean[:,None]*U.sum(0))/sd[:,None]
emb/=np.sqrt(len(template_idx))
x=emb[[gene_index[t] for t in targets]].astype(np.float32)
y=np.zeros((len(targets),len(panel)),dtype=np.float32)
for i in train_idx:
    expr=np.asarray(norm[dev & (labels==targets[i])][:,genes].mean(0)).ravel()
    y[i]=expr-ctrl_mean[genes]
static,parts=train(x,y,train_idx,42)
arms={'static':static,'zero':np.zeros_like(static)}
for name,pred in parts.items():
    arms[name]=pred
    arms[name+'_half']=(static+pred)/2

def h5ad(file,counts,tags):
    counts=sparse.csr_matrix(counts,dtype=np.int32)
    assert counts.shape==(len(tags),len(panel)) and np.all(counts.data>=0)
    assert np.all(np.asarray(counts.sum(1)).ravel()>0)
    text=h5py.string_dtype('utf-8')
    def array(group,key,values):
        data=group.create_dataset(key,data=np.asarray(values,dtype=object),dtype=text)
        data.attrs.update({'encoding-type':'string-array','encoding-version':'0.2.0'})
    with h5py.File(file,'w') as a:
        a.attrs.update({'encoding-type':'anndata','encoding-version':'0.1.0'})
        mx=a.create_group('X')
        mx.attrs.update({'encoding-type':'csr_matrix','encoding-version':'0.1.0','shape':counts.shape})
        for key,v in [('data',counts.data),('indices',counts.indices),('indptr',counts.indptr)]:
            mx.create_dataset(key,data=v,compression='gzip')
        for key,index,fields in [('obs',[str(i) for i in range(len(tags))],{'target':tags}),('var',panel,{})]:
            group=a.create_group(key)
            group.attrs.update({'encoding-type':'dataframe','encoding-version':'0.2.0','_index':'_index'})
            group.attrs.create('column-order',list(fields),dtype=text)
            array(group,'_index',list(index))
            for name,values in fields.items():array(group,name,list(values))

raw=X[:,genes].tocsr()
nonempty=np.asarray(raw.sum(1)).ravel()>0
template_idx=template_idx[nonempty[template_idx]]
templates=raw[template_idx].toarray().astype(np.int32)
depth=templates.sum(1)
samples=[]
for split,panel_targets,keep,score_control in [('dev',val_targets,dev,dev_score_idx),('test',test_targets,test,test_score_idx)]:
    dest=output/split
    dest.mkdir(exist_ok=True)
    idx=np.flatnonzero(keep&np.isin(labels,panel_targets)&nonempty)
    score_control=score_control[nonempty[score_control]]
    ids=np.r_[score_control,idx]
    h5ad(dest/'real.h5ad',raw[ids],labels[ids])
    # The scale reference borrows observed means ONLY for the reference arm.
    # Equal counts for each target and a constant expected profile match the
    # generic-response baseline definition. Candidate outputs never read it.
    means=np.stack([np.asarray(raw[idx[labels[idx]==t]].mean(0)).ravel() for t in panel_targets])
    avg=means.mean(0)
    integer=np.rint(avg).astype(np.int32)
    assert integer.sum()>0
    pred_control=templates[:min(100,len(templates))]
    refblocks=[pred_control]
    reftags=[control]*len(pred_control)
    for t in panel_targets:
        refblocks.append(np.repeat(integer[None,:],64,axis=0))
        reftags.extend([t]*64)
    h5ad(dest/'scale_baseline.h5ad',np.vstack(refblocks),reftags)
    for arm,pred in arms.items():
        target_rows=[]
        gt=[control]*len(pred_control)
        for t in panel_targets:
            index=int(np.flatnonzero(targets==t)[0])
            key=int(hashlib.sha256(t.encode()).hexdigest()[:8],16)
            rand=np.random.default_rng(key)
            chosen=rand.integers(0,len(templates),size=64)
            source_counts=templates[chosen]
            if arm=='zero':
                changed=source_counts
            else:
                weighted=source_counts*np.exp(np.clip(pred[index],-2,2))[None,:]
                prob=weighted/weighted.sum(1,keepdims=True)
                changed=np.stack([rand.multinomial(int(n),r) for n,r in zip(depth[chosen],prob)])
            target_rows.append(changed)
            gt.extend([t]*len(changed))
        h5ad(dest/f'{arm}.h5ad',np.vstack([pred_control,*target_rows]),gt)
    samples.append(dict(split=split,targets=list(panel_targets),control_cells=len(score_control),
                        real_cells=len(ids),perturbation_cells={t:int((labels[idx]==t).sum()) for t in panel_targets}))
if set(train_targets)&set(test_targets) or set(val_targets)&set(test_targets):
    raise ValueError('unexpected perturbation overlap')
meta=dict(source='GSE92872',input_md5='c797d8e0320afcc0cc2a94e94805b142',
    source_cells=len(labels),readout_genes=len(panel),train_targets=list(train_targets),splits=samples,
    groups={'dev_replicates':['1','2','3'],'test_replicates':test_replicates,'state':args.state},
    template_controls=len(templates),test_control_overlap=len(set(template_idx)&set(test_score_idx)),
    seed=42, model='conditional VAE; frozen output adapter; mean and ridge comparators')
(experiment/'prediction_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print(json.dumps(meta),flush=True)


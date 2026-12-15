"""Official GEARS (Roohani et al., Nat. Biotechnol. 2024; package `cell-gears` 0.1.2) on our CV folds.

Step 1 (once per dataset):  --process   builds the GEARS dataset (log-normalised, top HVGs + read-out panel).
Step 2 (per fold):          --fold k    trains GEARS on the perturbations outside fold k (10% of them used for
                                        early-stopping validation) and predicts every fold-k perturbation that
                                        GEARS can represent (all member genes in its GO perturbation graph).
Predictions are stored as effects (predicted - mean control expression) on the MagAOP read-out panel.
"""
from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse

from magaop_cell.metrics import make_cv_split


def gears_condition(name: str, sep: str) -> str:
    parts = name.split(sep)
    return parts[0] + "+ctrl" if len(parts) == 1 else "+".join(parts)


def process(args) -> None:
    from gears import PertData

    t = np.load(args.targets, allow_pickle=True)
    keep = {str(n): gears_condition(str(n), args.sep) for n in t["names"]}
    A = ad.read_h5ad(args.h5ad)
    if "gene_symbol" in A.var or "gene_name" in A.var:
        col = "gene_symbol" if "gene_symbol" in A.var else "gene_name"
        A.var_names = A.var[col].astype(str).values
        A.var_names_make_unique()
    lab = A.obs[args.pert_col].astype(str).values
    if args.ctrl_regex:
        lab = np.array(["control" if re.search(args.ctrl_regex, l) else l for l in lab])
    if args.gene_prefix:
        lab = np.array([l if l == "control" else l.split("_")[0] for l in lab])
    cond = np.array(["ctrl" if l == "control" else keep.get(l, "") for l in lab])
    A = A[cond != ""].copy()
    if not sparse.issparse(A.X):
        A.X = sparse.csr_matrix(A.X, dtype=np.float32)
    else:
        A.X = A.X.tocsr().astype(np.float32)
    A.obs = A.obs.assign(condition=cond[cond != ""], cell_type=args.name)[["condition", "cell_type"]]
    sc.pp.normalize_total(A, target_sum=1e4)
    sc.pp.log1p(A)
    sc.pp.highly_variable_genes(A, n_top_genes=args.n_hvg)
    panel = set(map(str, t["panel"]))
    A = A[:, A.var["highly_variable"].values | A.var_names.isin(panel)].copy()
    A.var = A.var.assign(gene_name=A.var_names.astype(str))[["gene_name"]]
    pd_ = PertData(str(args.work))
    pd_.new_data_process(dataset_name=args.name, adata=A)
    print("processed", A.shape)


def run_fold(args) -> None:
    import torch
    from gears import GEARS, PertData

    t = np.load(args.targets, allow_pickle=True)
    names = np.array([str(n) for n in t["names"]])
    tr, inner, outer, test = make_cv_split(t["ids"], args.fold, args.folds)
    pd_ = PertData(str(args.work))
    pd_.load(data_path=str(args.work / args.name))
    avail = set(pd_.adata.obs["condition"].unique())
    graph = set(pd_.pert_names)
    ok = lambda n: gears_condition(n, args.sep) in avail and all(g in graph for g in n.split(args.sep))
    fit = np.concatenate([tr, inner, outer])
    fit = fit[[ok(names[i]) for i in fit]]
    rng = np.random.default_rng(args.fold)
    val = rng.choice(fit, size=max(1, len(fit) // 10), replace=False)
    trn = np.setdiff1d(fit, val)
    tst = np.array([i for i in test if ok(names[i])])
    split = {"train": ["ctrl"] + [gears_condition(names[i], args.sep) for i in trn],
             "val": [gears_condition(names[i], args.sep) for i in val],
             "test": [gears_condition(names[i], args.sep) for i in tst]}
    sp = args.work / f"{args.name}_split_fold{args.fold}.pkl"
    pickle.dump(split, open(sp, "wb"))
    pd_.prepare_split(split="custom", seed=args.fold, split_dict_path=str(sp))
    pd_.get_dataloader(batch_size=32, test_batch_size=128)
    torch.manual_seed(args.fold)
    np.random.seed(args.fold)
    m = GEARS(pd_, device="cuda")
    m.model_initialize(hidden_size=64)
    m.train(epochs=args.epochs, lr=1e-3)
    genes = list(pd_.adata.var["gene_name"].values)
    gidx = np.array([genes.index(g) for g in map(str, t["panel"])])
    ctrl = np.asarray(pd_.adata[pd_.adata.obs["condition"] == "ctrl"].X.mean(0)).ravel()
    pred = np.full((len(names), len(gidx)), np.nan, dtype=np.float32)
    for i in tst:
        pert = names[i].split(args.sep)
        out = m.predict([pert])
        pred[i] = (np.asarray(out["_".join(pert)]).ravel() - ctrl)[gidx]
    np.savez_compressed(args.work / f"{args.name}_gears_fold{args.fold}.npz", pred=pred, test=tst)
    print("fold", args.fold, "train", len(trn), "val", len(val), "test", len(tst), "of", len(test))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad", type=Path)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="GEARS data dir (contains gene2go_all.pkl etc.)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--pert-col", default="perturbation")
    ap.add_argument("--sep", default="_")
    ap.add_argument("--ctrl-regex", default="")
    ap.add_argument("--gene-prefix", action="store_true")
    ap.add_argument("--n-hvg", type=int, default=5000)
    ap.add_argument("--process", action="store_true")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    process(args) if args.process else run_fold(args)


if __name__ == "__main__":
    main()

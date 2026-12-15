"""Generic control-only feature builder for any scPerturb-format Perturb-seq h5ad.

Generalises `prepare_k562.py` to external datasets (Norman 2019, Adamson 2016, Replogle RPE1):
  * perturbation labels may be single genes or combinations joined by `--sep` (e.g. "CBL_PTPN12");
  * features of a multi-gene perturbation are the mean of its member-gene features (PPR seeds are summed);
  * every gene-gene statistic is computed from control cells only (no perturbed-cell information);
  * outputs the same two .npz schemas consumed by `run_external.py` / `fit_magaop_v2`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
import torch

from magaop_cell.aop_ising import build_control_aop_basis
from magaop_cell.metrics import hash_target_names

CTRL_LABELS = {"control", "non-targeting", "nontargeting", "ntc", "ctrl", "non-targeting control"}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def log1p_cp10k(x) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    x = sparse.csr_matrix(x, dtype=np.float32)
    lib = np.asarray(x.sum(axis=1)).ravel()
    ng = np.diff(x.indptr).astype(np.float32)
    xn = sparse.csr_matrix(x.multiply((1e4 / np.maximum(lib, 1.0))[:, None]))
    np.log1p(xn.data, out=xn.data)
    return xn, lib.astype(np.float32), ng


def multiscale_views(S: torch.Tensor, members: list[list[int]], top: torch.Tensor) -> dict[str, np.ndarray]:
    """Same multi-scale co-expression views as prepare_k562.build_multiscale_views, for gene sets."""
    n_vars, dev = S.shape[0], S.device
    evals, evecs = torch.linalg.eigh(S)
    evals, evecs = evals.flip(0).clamp(min=1e-5), evecs.flip(1)
    pca96 = evecs[:, :96] * evals[:96].sqrt()[None, :]
    pca64 = pca96[:, :64]
    en = torch.nn.functional.normalize(pca96, dim=1)
    sim = en @ en.T
    sim.fill_diagonal_(-1.0)

    # perturbation -> gene-set averaging operator (n_pert, n_vars)
    E = torch.zeros((len(members), n_vars), device=dev)
    for i, m in enumerate(members):
        E[i, m] = 1.0 / len(m)

    def knn(k):
        tv, ti = torch.topk(sim, k=k, dim=1)
        A = torch.zeros((n_vars, n_vars), device=dev)
        rows = torch.arange(n_vars, device=dev).unsqueeze(1).expand(-1, k).reshape(-1)
        A[rows, ti.reshape(-1)] = tv.reshape(-1).clamp(min=0.0)
        A = 0.5 * (A + A.T)
        deg = A.sum(1).clamp(min=1e-8)
        isd = deg.rsqrt()
        return A / deg[:, None], A * isd[:, None] * isd[None, :]

    def ppr(W, alpha, steps):
        H = E.clone()
        for _ in range(steps):
            H = alpha * E + (1.0 - alpha) * (H @ W)
        Hn = torch.nn.functional.normalize(H, dim=1)
        K = Hn @ Hn.T
        K = 0.5 * (K + K.T)
        K.fill_diagonal_(1.0)
        return K

    out = {}
    for k, a, st in ((12, 0.35, 15), (25, 0.30, 16), (45, 0.20, 18)):
        P, W = knn(k)
        d1 = P @ pca64
        out[f"coexp{k}"] = E @ torch.cat([d1, P @ d1], 1)
        out[f"K_ppr{k}"] = ppr(W, a, st)
        if k == 25:
            P25 = P
    S_pos = torch.nn.functional.normalize((E @ S).clamp(min=0.02), dim=1)
    K_pos = S_pos @ S_pos.T
    K_pos = 0.5 * (K_pos + K_pos.T)
    K_pos.fill_diagonal_(1.0)
    coreg = S[:, top]
    out.update(
        pca96=E @ pca96, K_pos02=K_pos, coreg512=E @ coreg,
        coreg512_diff=E @ (0.55 * coreg + 0.45 * (P25 @ coreg)),
    )
    return {k: v.cpu().numpy().astype(np.float32) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output prefix, e.g. data/norman")
    ap.add_argument("--pert-col", default="perturbation")
    ap.add_argument("--batch-col", default="")
    ap.add_argument("--sep", default="_")
    ap.add_argument("--n-hvg", type=int, default=512)
    ap.add_argument("--n-feature-genes", type=int, default=8000)
    ap.add_argument("--min-cells", type=int, default=20)
    ap.add_argument("--drop-targets-from-panel", action="store_true",
                    help="remove every screened target gene from the read-out panel (used for CRISPRa)")
    ap.add_argument("--ctrl-regex", default="", help="extra regex identifying control labels, e.g. '\\(mod\\)'")
    ap.add_argument("--gene-prefix", action="store_true",
                    help="labels look like GENE_guideID: keep only the part before the first '_' (Adamson)")
    ap.add_argument("--nperts-col", default="", help="if set, keep only cells with nperts<=1 (drops multiplets)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device(args.device)

    A = ad.read_h5ad(args.h5ad)
    if args.nperts_col:
        A = A[A.obs[args.nperts_col].astype(float) <= 1].copy()
    A = A[~A.obs[args.pert_col].astype(str).isin(["nan", "None", ""])].copy()
    syms = np.asarray(A.var["gene_symbol"] if "gene_symbol" in A.var else A.var_names).astype(str)
    labels = A.obs[args.pert_col].astype(str).values
    if args.ctrl_regex:
        import re
        rx = re.compile(args.ctrl_regex)
        labels = np.array(["control" if rx.search(l) else l for l in labels])
    if args.gene_prefix:
        labels = np.array([l if l == "control" else l.split("_")[0] for l in labels])
    isctrl = np.array([l.lower() in CTRL_LABELS for l in labels])
    batch = (np.unique(A.obs[args.batch_col].astype(str).values, return_inverse=True)[1]
             if args.batch_col and args.batch_col in A.obs else np.zeros(A.n_obs, dtype=int))
    X, lib, ng = log1p_cp10k(A.X)
    del A

    Xc = X[isctrl]
    mean_c = np.asarray(Xc.mean(0)).ravel()
    var_c = np.maximum(np.asarray(Xc.multiply(Xc).mean(0)).ravel() - mean_c ** 2, 0.0)
    det_c = np.asarray((Xc > 0).mean(0)).ravel()

    # candidate perturbations: every member gene must be measured and variable in controls
    uniq, inv = np.unique(labels, return_inverse=True)
    counts = np.bincount(inv)
    sym2i = {}
    for i, s in enumerate(syms):
        sym2i.setdefault(s, i)
    pert_members, pert_names, pert_rows = [], [], []
    for u, name in enumerate(uniq):
        if name.lower() in CTRL_LABELS or counts[u] < args.min_cells:
            continue
        genes = [g for g in name.split(args.sep) if g and g.lower() not in CTRL_LABELS]
        if not genes or any(g not in sym2i or var_c[sym2i[g]] <= 1e-8 for g in genes):
            continue
        pert_names.append(name)
        pert_members.append([sym2i[g] for g in genes])
        pert_rows.append(u)
    target_genes = sorted({g for m in pert_members for g in m})

    # feature gene universe: top expressed genes in control + all target genes
    feat = np.argsort(-mean_c * (det_c > 0.01), kind="stable")[: args.n_feature_genes]
    feat = np.unique(np.concatenate([feat, target_genes]))
    remap = {g: i for i, g in enumerate(feat)}
    members_f = [[remap[g] for g in m] for m in pert_members]

    # read-out panel: top-variance control genes (optionally excluding screened targets)
    excluded = set(target_genes) if args.drop_targets_from_panel else set()
    order = [g for g in np.argsort(-var_c, kind="stable") if g not in excluded and det_c[g] > 0.01]
    panel = np.array(order[: args.n_hvg])
    panel_syms = syms[panel]
    top_f = torch.tensor([remap[g] if g in remap else -1 for g in panel], device=dev)
    if (top_f < 0).any():  # make sure panel genes are part of the feature universe
        feat = np.unique(np.concatenate([feat, panel]))
        remap = {g: i for i, g in enumerate(feat)}
        members_f = [[remap[g] for g in m] for m in pert_members]
        top_f = torch.tensor([remap[g] for g in panel], device=dev)

    # batch-matched pseudo-bulk deltas on the panel
    Xp = X[:, panel].toarray().astype(np.float64)
    nb = int(batch.max()) + 1
    cmean = np.zeros((nb, len(panel)))
    hasc = np.zeros(nb, dtype=bool)
    for b in range(nb):
        m = isctrl & (batch == b)
        if m.sum() >= 20:
            cmean[b], hasc[b] = Xp[m].mean(0), True
    gmean = Xp[isctrl].mean(0)
    cmean[~hasc] = gmean
    ctrl_var = np.maximum(Xp[isctrl].var(0), 1e-6)
    y, ylv, n = [], [], []
    for u in pert_rows:
        m = inv == u
        d = Xp[m] - cmean[batch[m]]
        mu = d.mean(0)
        y.append(mu)
        ylv.append(np.log(np.maximum(d.var(0), 1e-6) / ctrl_var))
        n.append(int(m.sum()))
    y, ylv = np.asarray(y, np.float32), np.asarray(ylv, np.float32)
    psym = {s: j for j, s in enumerate(panel_syms)}
    cis = np.array([psym.get(name.split(args.sep)[0], -1) if len(m) == 1 else -1
                    for name, m in zip(pert_names, pert_members)])
    n_genes_in_pert = np.array([len(m) for m in pert_members])

    # control-only gene-gene correlation (within-batch centred; library/detection/MT residualised)
    C = torch.tensor(Xc[:, feat].toarray(), dtype=torch.float32, device=dev)
    cb = batch[isctrl]
    ll = torch.tensor(np.log1p(lib[isctrl]), device=dev)
    ln = torch.tensor(np.log1p(ng[isctrl]), device=dev)
    mt = torch.tensor(np.array([s.startswith("MT-") for s in syms[feat]]), device=dev)
    pmt = C[:, mt].mean(1) if mt.any() else torch.zeros(len(C), device=dev)
    C_wb, C_res = C.clone(), torch.empty_like(C)
    for b in np.unique(cb):
        bm = torch.tensor(cb == b, device=dev)
        Cb = C[bm]
        C_wb[bm] = Cb - Cb.mean(0, keepdim=True)
        if int(bm.sum()) >= 12:
            D = torch.stack([torch.ones(int(bm.sum()), device=dev), ll[bm] - ll[bm].mean(),
                             ln[bm] - ln[bm].mean(), pmt[bm] - pmt[bm].mean()], 1)
            C_res[bm] = Cb - D @ torch.linalg.solve(D.T @ D + 1e-3 * torch.eye(4, device=dev), D.T @ Cb)
        else:
            C_res[bm] = C_wb[bm]

    def corr(Z):
        Z = Z / Z.std(0, unbiased=False, keepdim=True).clamp(min=1e-6)
        S = (Z.T @ Z) / float(len(Z))
        return 0.5 * (S + S.T)

    S_wb, S_res = corr(C_wb), corr(C_res)
    del C, C_wb, C_res
    d_wb = multiscale_views(S_wb, members_f, top_f)
    d_res = multiscale_views(S_res, members_f, top_f)
    S_panel = S_wb[top_f][:, top_f].cpu().numpy()
    M_aop, ke_names, n_named = build_control_aop_basis(panel_syms, S_panel, n_modules=32)
    mie = np.concatenate([d_wb["coreg512"] @ M_aop, d_wb["coreg512_diff"] @ M_aop,
                          d_res["coreg512"] @ M_aop, d_res["coreg512_diff"] @ M_aop], 1).astype(np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        f"{args.out}_targets.npz", ids=hash_target_names(pert_names), names=np.array(pert_names),
        y=y, y_logvar=ylv, ctrl_var=ctrl_var.astype(np.float32), cis=cis, n=np.array(n),
        n_genes_in_pert=n_genes_in_pert, panel=panel_syms,
    )
    np.savez_compressed(
        f"{args.out}_features.npz", M_aop32=M_aop, ke32_names=ke_names, n_named=np.int32(n_named), mie_4ch=mie,
        **{f"res_{k}": v for k, v in d_res.items()}, **{f"wb_{k}": v for k, v in d_wb.items()},
    )
    meta = dict(h5ad=str(args.h5ad), md5=md5sum(args.h5ad), n_cells=int(len(labels)), n_ctrl=int(isctrl.sum()),
                n_batches=int(nb), n_perturbations=len(pert_names),
                n_multi_gene=int((n_genes_in_pert > 1).sum()), n_feature_genes=int(len(feat)),
                n_panel=int(len(panel)), n_cis_in_panel=int((cis >= 0).sum()),
                dropped_targets_from_panel=bool(args.drop_targets_from_panel), sec=round(time.time() - t0, 1))
    Path(f"{args.out}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

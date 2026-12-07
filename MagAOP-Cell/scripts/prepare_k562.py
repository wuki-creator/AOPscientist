"""Self-contained K562 control-only multi-scale feature builder for MagAOP-Cell v2.

Computes strictly control-only (zero perturbed cells!) multi-scale neighborhood diffusion
(k=12 complex, k=25 module, k=45 pathway), PPR Gram kernels, and clean 32-module AOP basis
directly from Replogle K562 `source.h5ad` (MD5 verified). Builds both full 48-batch ID cache
and strict 38-batch OOD cache (zero OOD-batch control cells).
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
import torch

from magaop_cell.aop_ising import build_control_aop_basis
from magaop_cell.metrics import hash_target_names

EXPECTED_MD5 = "d8cba17576d1a8afc0f7d71b79cad0f7"


def verify_md5(path: Path, expected: str = EXPECTED_MD5) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if expected and digest != expected:
        raise ValueError(f"MD5 mismatch for {path}: got {digest}, expected {expected}")
    return digest


def log1p_cp10k(x_csr) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    x = sparse.csr_matrix(x_csr, dtype=np.float32)
    x.eliminate_zeros()
    lib = np.asarray(x.sum(axis=1)).ravel()
    ngenes = np.diff(x.indptr).astype(np.float32)
    x_norm = x.multiply((1e4 / np.maximum(lib, 1.0))[:, None]).tocsr()
    np.log1p(x_norm.data, out=x_norm.data)
    return x_norm, lib.astype(np.float32), ngenes


def build_multiscale_views(S: torch.Tensor, g_idx_t: torch.Tensor, top512_t: torch.Tensor) -> dict[str, np.ndarray]:
    n_vars = S.shape[0]
    evals, evecs = torch.linalg.eigh(S)
    evals = evals.flip(0).clamp(min=1e-5)
    evecs = evecs.flip(1)

    pca96 = evecs[:, :96] * evals[:96].sqrt()[None, :]
    pca64 = pca96[:, :64]
    en = torch.nn.functional.normalize(pca96, p=2, dim=1)
    sim = en @ en.T
    sim.fill_diagonal_(-1.0)

    def _knn(k_nn: int):
        top_v, top_i = torch.topk(sim, k=k_nn, dim=1)
        A = torch.zeros((n_vars, n_vars), dtype=torch.float32, device=S.device)
        rows = torch.arange(n_vars, device=S.device).unsqueeze(1).expand(-1, k_nn).reshape(-1)
        A[rows, top_i.reshape(-1)] = top_v.reshape(-1).clamp(min=0.0)
        A = 0.5 * (A + A.T)
        deg = A.sum(dim=1).clamp(min=1e-8)
        P = A / deg[:, None]
        inv_sd = deg.rsqrt()
        return P, A * inv_sd[:, None] * inv_sd[None, :]

    def _ppr(W_sym: torch.Tensor, alpha: float, steps: int = 16) -> torch.Tensor:
        E0 = torch.zeros((len(g_idx_t), n_vars), dtype=torch.float32, device=S.device)
        E0[torch.arange(len(g_idx_t), device=S.device), g_idx_t] = 1.0
        H = E0.clone()
        for _ in range(steps):
            H = alpha * E0 + (1.0 - alpha) * (H @ W_sym)
        Hn = torch.nn.functional.normalize(H, p=2, dim=1)
        K = 0.5 * (Hn @ Hn.T + (Hn @ Hn.T).T)
        K.fill_diagonal_(1.0)
        return K

    P12, W12 = _knn(12)
    P25, W25 = _knn(25)
    P45, W45 = _knn(45)

    def _diff2(P):
        d1 = P @ pca64
        return torch.cat([d1, P @ d1], dim=1)

    S_sub = S[g_idx_t]
    S_pos = torch.nn.functional.normalize(S_sub.clamp(min=0.02), p=2, dim=1)
    K_pos02 = 0.5 * (S_pos @ S_pos.T + (S_pos @ S_pos.T).T)
    K_pos02.fill_diagonal_(1.0)

    coreg_raw = S[:, top512_t]
    coreg_diff = 0.55 * coreg_raw + 0.45 * (P25 @ coreg_raw)

    return dict(
        pca96=pca96[g_idx_t].cpu().numpy().astype(np.float32),
        coexp12=_diff2(P12)[g_idx_t].cpu().numpy().astype(np.float32),
        coexp25=_diff2(P25)[g_idx_t].cpu().numpy().astype(np.float32),
        coexp45=_diff2(P45)[g_idx_t].cpu().numpy().astype(np.float32),
        K_ppr12=_ppr(W12, 0.35, 15).cpu().numpy().astype(np.float32),
        K_ppr25=_ppr(W25, 0.30, 16).cpu().numpy().astype(np.float32),
        K_ppr45=_ppr(W45, 0.20, 18).cpu().numpy().astype(np.float32),
        K_pos02=K_pos02.cpu().numpy().astype(np.float32),
        coreg512=coreg_raw[g_idx_t].cpu().numpy().astype(np.float32),
        coreg512_diff=coreg_diff[g_idx_t].cpu().numpy().astype(np.float32),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage control-only K562 caches from source.h5ad.")
    ap.add_argument("--h5ad", type=Path, required=True, help="Path to Replogle K562 source.h5ad.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for prepared .npz caches.")
    ap.add_argument("--skip-md5", action="store_true")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_md5:
        print(f"Verifying MD5 of {args.h5ad}...", flush=True)
        verify_md5(args.h5ad)
    dev = torch.device(args.device)

    with h5py.File(args.h5ad, "r") as a:
        X = a["X"]
        n_obs = X.shape[0]
        symbols = a["var/gene_name"].asstr()[:]
        valid_genes = {v: i for i, v in enumerate(symbols) if v}
        group = a["obs"]["perturbation"]
        labels = group["categories"].asstr()[:][group["codes"][:]]
        target_names, target = np.unique(labels, return_inverse=True)
        isctrl = np.array(
            [v.lower() in ("control", "non-targeting", "nontargeting", "non-targeting control", "ntc") for v in labels]
        )
        batches, batch = np.unique(a["obs/batch"][:], return_inverse=True)
        n_batches = len(batches)
        ctrl_batch = batch[isctrl]

        ctrl_list, lib_list, ng_list = [], [], []
        cs = X.chunks[0] if X.chunks else 4096
        for i in range(0, n_obs, cs):
            m = isctrl[i : i + cs]
            if m.any():
                xn, lib, ng = log1p_cp10k(X[i : i + cs][m])
                ctrl_list.append(xn)
                lib_list.append(lib)
                ng_list.append(ng)
        ctrl_all = sparse.vstack(ctrl_list).tocsr()
        lib_all = np.concatenate(lib_list)
        ng_all = np.concatenate(ng_list)

        mean = np.asarray(ctrl_all.mean(axis=0)).ravel()
        var = np.maximum(np.asarray(ctrl_all.power(2).mean(axis=0)).ravel() - mean ** 2, 0.0)
        top512 = np.argsort(-var, kind="stable")[:512]
        top512_syms = symbols[top512]

        # Batch-matched perturbation means & variances
        cmean = np.zeros((n_batches, 512), dtype=np.float64)
        for b in np.unique(ctrl_batch):
            cmean[b] = ctrl_all[ctrl_batch == b][:, top512].toarray().mean(axis=0)
        hasctrl = np.bincount(ctrl_batch, minlength=n_batches) > 0
        ood_batches = set(range(n_batches - 10, n_batches))

        count = np.zeros(len(target_names), dtype=int)
        delta = np.zeros((len(target_names), 512), dtype=np.float64)
        delta_sq = np.zeros((len(target_names), 512), dtype=np.float64)
        in_count = np.zeros(len(target_names), dtype=int)
        in_delta = np.zeros((len(target_names), 512), dtype=np.float64)
        ood_count = np.zeros(len(target_names), dtype=int)
        ood_delta = np.zeros((len(target_names), 512), dtype=np.float64)

        for i in range(0, n_obs, cs):
            b = batch[i : i + cs]
            tids = target[i : i + cs]
            take = hasctrl[b] & ~isctrl[i : i + cs]
            if not take.any():
                continue
            vals, _, _ = log1p_cp10k(X[i : i + cs][take])
            diff = vals[:, top512].toarray() - cmean[b[take]]
            np.add.at(delta, tids[take], diff)
            np.add.at(delta_sq, tids[take], diff ** 2)
            np.add.at(count, tids[take], 1)
            in_m = np.array([bb not in ood_batches for bb in b[take]])
            if in_m.any():
                np.add.at(in_delta, tids[take][in_m], diff[in_m])
                np.add.at(in_count, tids[take][in_m], 1)
            if (~in_m).any():
                np.add.at(ood_delta, tids[take][~in_m], diff[~in_m])
                np.add.at(ood_count, tids[take][~in_m], 1)

    use = [i for i, n in enumerate(target_names) if count[i] >= 20 and n in valid_genes and var[valid_genes[n]] > 1e-8]
    selected = [str(target_names[i]) for i in use]
    g_idx = [valid_genes[n] for n in selected]
    ids = hash_target_names(selected)
    y_mean = (delta[use] / count[use, None]).astype(np.float32)
    y_var = np.maximum(delta_sq[use] / count[use, None] - y_mean ** 2, 1e-6).astype(np.float32)
    ctrl_var = np.maximum(var[top512], 1e-6).astype(np.float32)
    y_logvar = np.log(y_var / ctrl_var[None, :]).astype(np.float32)
    cis = np.array([np.where(top512_syms == n)[0][0] if n in top512_syms else -1 for n in selected])

    np.savez_compressed(
        args.out_dir / "k562_rich_features_v2.npz",
        ids=ids, names=np.array(selected), y=y_mean, y_logvar=y_logvar, ctrl_var=ctrl_var, cis=cis,
        n=count[use], y_in=np.divide(in_delta[use], np.maximum(in_count[use, None], 1)).astype(np.float32),
        n_in=in_count[use], y_ood=np.divide(ood_delta[use], np.maximum(ood_count[use, None], 1)).astype(np.float32),
        n_ood=ood_count[use],
    )

    def _build_cache(mask: np.ndarray, fname: str):
        c_sub = ctrl_all[mask]
        cb = ctrl_batch[mask]
        Xg = torch.tensor(c_sub.toarray(), dtype=torch.float32, device=dev)
        mt_m = np.array([str(s).startswith("MT-") for s in symbols])
        pct_mt = Xg[:, mt_m].mean(dim=1) if mt_m.any() else torch.zeros(len(Xg), device=dev)
        ll = torch.tensor(np.log1p(lib_all[mask]), dtype=torch.float32, device=dev)
        ln = torch.tensor(np.log1p(ng_all[mask]), dtype=torch.float32, device=dev)

        X_wb, X_res = Xg.clone(), torch.empty_like(Xg)
        for b in np.unique(cb):
            bm = torch.tensor(cb == b, device=dev)
            nb = int(bm.sum().item())
            Xb = Xg[bm]
            X_wb[bm] = Xb - Xb.mean(0, keepdim=True)
            if nb >= 12:
                C = torch.stack([torch.ones(nb, device=dev), ll[bm] - ll[bm].mean(), ln[bm] - ln[bm].mean(), pct_mt[bm] - pct_mt[bm].mean()], dim=1)
                beta = torch.linalg.solve(C.T @ C + 1e-3 * torch.eye(4, device=dev), C.T @ Xb)
                X_res[bm] = Xb - C @ beta
            else:
                X_res[bm] = X_wb[bm]

        Z_wb = X_wb / X_wb.std(0, unbiased=False, keepdim=True).clamp(min=1e-6)
        S_wb = 0.5 * ((Z_wb.T @ Z_wb) / float(len(Xg)) + ((Z_wb.T @ Z_wb) / float(len(Xg))).T)
        Z_res = X_res / X_res.std(0, unbiased=False, keepdim=True).clamp(min=1e-6)
        S_res = 0.5 * ((Z_res.T @ Z_res) / float(len(Xg)) + ((Z_res.T @ Z_res) / float(len(Xg))).T)

        g_t = torch.tensor(g_idx, dtype=torch.long, device=dev)
        t_t = torch.tensor(top512, dtype=torch.long, device=dev)
        d_res = build_multiscale_views(S_res, g_t, t_t)
        d_wb = build_multiscale_views(S_wb, g_t, t_t)
        M_aop32, ke_names, n_named = build_control_aop_basis(top512_syms, S_wb[t_t][:, t_t].cpu().numpy(), n_modules=32)
        mie_4ch = np.concatenate([
            d_wb["coreg512"] @ M_aop32, d_wb["coreg512_diff"] @ M_aop32,
            d_res["coreg512"] @ M_aop32, d_res["coreg512_diff"] @ M_aop32,
        ], axis=1).astype(np.float32)

        out = dict(M_aop32=M_aop32, ke32_names=ke_names, n_named=np.int32(n_named), mie_4ch=mie_4ch)
        for k, v in d_res.items():
            out[f"res_{k}"] = v
        for k, v in d_wb.items():
            out[f"wb_{k}"] = v
        np.savez_compressed(args.out_dir / fname, **out)

    _build_cache(np.ones(len(ctrl_batch), dtype=bool), "k562_v4b_multiscale_id.npz")
    _build_cache(ctrl_batch < (n_batches - 10), "k562_v4b_multiscale_strict_ood.npz")
    print(f"Prepared K562 ID & strict 38-batch OOD caches in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

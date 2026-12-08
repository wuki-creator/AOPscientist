"""Self-contained CLI runner for MagAOP-Cell (supports --synthetic CPU mode and real K562 data)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from magaop_cell.aop_ising import build_control_aop_basis
from magaop_cell.metrics import compute_pds, hash_target_names, make_sealed_split, per_target_metrics
from magaop_cell.trainer import fit_magaop_v2


def _summarize(out: dict, y: np.ndarray, cis: np.ndarray, test: np.ndarray, keys: tuple[str, ...], extended: bool = False) -> dict:
    summary = {}
    for key in keys:
        m = per_target_metrics(out[key][test], y[test], cis[test])
        pds = compute_pds(out[key][test], y[test], cis[test])
        row = dict(dPCC=round(float(m[:, 0].mean()), 5), MAE=round(float(m[:, 1].mean()), 5))
        if extended:
            row["Sign"] = round(float(m[:, 2].mean()), 5)
            row["Jacc50"] = round(float(m[:, 4].mean()), 5)
        row["PDS"] = round(float(pds.mean()), 5)
        summary[key] = row
    return summary


def make_synthetic_dataset(n_perts: int = 160, n_genes: int = 96, seed: int = 0) -> dict:
    """Create a realistic synthetic Perturb-seq benchmark for fast CPU verification."""
    rng = np.random.default_rng(seed)
    n_lat = 12
    W_ctrl = rng.normal(0.0, 1.0, size=(n_perts, n_lat)).astype(np.float32)
    W_ctrl /= np.maximum(np.linalg.norm(W_ctrl, axis=1, keepdims=True), 1e-6)
    gene_load = rng.normal(0.0, 0.5, size=(n_lat, n_genes)).astype(np.float32)
    ctrl_corr = np.nan_to_num(np.corrcoef(gene_load.T + rng.normal(0, 0.15, size=(n_genes, n_lat))), nan=0.0).astype(np.float32)
    np.fill_diagonal(ctrl_corr, 1.0)

    lin = W_ctrl @ gene_load
    y_true = (0.55 * lin + 0.20 * np.tanh(2.0 * lin) + rng.normal(0.0, 0.12, size=(n_perts, n_genes))).astype(np.float32)
    y_lv = (0.3 * np.abs(lin) + rng.normal(0.0, 0.15, size=(n_perts, n_genes))).astype(np.float32)
    x_pca = (W_ctrl @ rng.normal(0, 0.5, size=(n_lat, 24)) + rng.normal(0, 0.08, size=(n_perts, 24))).astype(np.float32)
    x_coexp = (W_ctrl @ rng.normal(0, 0.5, size=(n_lat, 32)) + rng.normal(0, 0.06, size=(n_perts, 32))).astype(np.float32)
    coreg = (lin + rng.normal(0, 0.15, size=(n_perts, n_genes))).astype(np.float32)

    M_aop, _, _ = build_control_aop_basis([f"G_{j:03d}" for j in range(n_genes)], ctrl_corr, n_modules=10, seed=seed)
    ids = hash_target_names([f"GENE_{i:04d}" for i in range(n_perts)])
    return dict(
        ids=ids, y=y_true, y_lv=y_lv, cis=np.full(n_perts, -1, dtype=np.int64),
        M_aop=M_aop, mie=coreg @ M_aop, x_pca=x_pca, x_coexp=x_coexp, coreg=coreg,
    )


def run_synthetic(backbone: str, seed: int, epochs: int, device: str) -> dict:
    t0 = time.time()
    d = make_synthetic_dataset(seed=seed)
    tr, inner, outer, test = make_sealed_split(d["ids"], seed=seed)
    out = fit_magaop_v2(
        rkhs_specs=[("ctrl_pca", d["x_pca"], None), ("coexp", d["x_coexp"], None)],
        neural_fields={"ctrl": d["x_pca"], "coexp": d["x_coexp"]},
        coreg_list=[d["coreg"]], M_aop=d["M_aop"], mie_ctrl=d["mie"],
        y_all=d["y"], y_lv_all=d["y_lv"], cis_all=d["cis"],
        tr=tr, inner=inner, outer=outer, backbone=backbone, seed=seed, neural_epochs=epochs, device=device,
    )
    summary = _summarize(out, d["y"], d["cis"], test, ("neural_e2e", "precision_e2e", "precision_corsi", "pareto_e2e", "pareto_corsi"))
    summary.update(elapsed_sec=round(time.time() - t0, 2), backbone=backbone, corsi_precision_promoted=out["corsi_precision"]["promoted"])
    return summary


def run_k562(data_dir: Path, backbone: str, seed: int, epochs: int, device: str) -> dict:
    t0 = time.time()
    v2 = np.load(data_dir / "k562_rich_features_v2.npz", allow_pickle=True)
    v4b = np.load(data_dir / "k562_v4b_multiscale_id.npz", allow_pickle=True)
    ids, y, y_lv, cis = v2["ids"], v2["y"], v2["y_logvar"], v2["cis"]
    tr, inner, outer, test = make_sealed_split(ids, seed=seed)

    rkhs_specs = [
        *((f"coexp_res{k}", v4b[f"res_coexp{k}"], v4b[f"res_K_ppr{k}"]) for k in (12, 25, 45)),
        *((f"coexp_wb{k}",  v4b[f"wb_coexp{k}"],  v4b[f"wb_K_ppr{k}"])  for k in (12, 25, 45)),
        ("ctrl_wb",  v4b["wb_pca96"],  v4b["wb_K_pos02"]),
        ("ctrl_res", v4b["res_pca96"], v4b["res_K_pos02"]),
    ]
    neural_fields = {
        "coexp_res": v4b["res_coexp25"], "coexp_wb": v4b["wb_coexp25"],
        "ctrl_res": v4b["res_pca96"],    "ctrl_wb": v4b["wb_pca96"],
    }
    out = fit_magaop_v2(
        rkhs_specs=rkhs_specs, neural_fields=neural_fields,
        coreg_list=[v4b["wb_coreg512"], v4b["wb_coreg512_diff"], v4b["res_coreg512"], v4b["res_coreg512_diff"]],
        M_aop=v4b["M_aop32"], mie_ctrl=v4b["mie_4ch"], y_all=y, y_lv_all=y_lv, cis_all=cis,
        tr=tr, inner=inner, outer=outer, backbone=backbone, seed=seed, neural_epochs=epochs, device=device,
    )
    summary = _summarize(out, y, cis, test, ("neural_e2e", "neural_high_pds", "precision_e2e", "precision_corsi", "pareto_e2e", "pareto_corsi"), extended=True)
    summary.update(elapsed_sec=round(time.time() - t0, 2), backbone=backbone, corsi_precision=out["corsi_precision"], corsi_pareto=out["corsi_pareto"])
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MagAOP-Cell benchmark (synthetic CPU or Replogle K562).")
    ap.add_argument("--synthetic", action="store_true", help="Run fast self-contained synthetic CPU benchmark.")
    ap.add_argument("--data-dir", type=Path, default=None, help="Directory with prepared K562 .npz caches.")
    ap.add_argument("--backbone", choices=("vae", "gnn", "transformer", "flow_ode"), default="vae")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.synthetic:
        res = run_synthetic(args.backbone, args.seed, args.epochs or 25, args.device)
    else:
        if args.data_dir is None:
            ap.error("Provide either --synthetic or --data-dir PATH.")
        res = run_k562(args.data_dir, args.backbone, args.seed, args.epochs or 95, args.device)

    text = json.dumps(res, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

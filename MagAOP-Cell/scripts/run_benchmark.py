"""Self-contained CLI runner for MagAOP-Cell v2 (supports --synthetic CPU mode and real K562 data)."""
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


def make_synthetic_dataset(n_perts: int = 160, n_genes: int = 96, seed: int = 0) -> dict:
    """Create a realistic synthetic Perturb-seq benchmark for fast CPU verification."""
    rng = np.random.default_rng(seed)
    n_lat = 12
    W_ctrl = rng.normal(0.0, 1.0, size=(n_perts, n_lat)).astype(np.float32)
    W_ctrl /= np.maximum(np.linalg.norm(W_ctrl, axis=1, keepdims=True), 1e-6)
    gene_load = rng.normal(0.0, 0.5, size=(n_lat, n_genes)).astype(np.float32)
    ctrl_corr = np.corrcoef(gene_load.T + rng.normal(0, 0.15, size=(n_genes, n_lat)))
    ctrl_corr = np.nan_to_num(ctrl_corr, nan=0.0).astype(np.float32)
    np.fill_diagonal(ctrl_corr, 1.0)

    # Perturbation response has structured latent + nonlinear + sparse target-specific effects
    y_true = (
        0.55 * (W_ctrl @ gene_load)
        + 0.20 * np.tanh(2.0 * (W_ctrl @ gene_load))
        + rng.normal(0.0, 0.12, size=(n_perts, n_genes))
    ).astype(np.float32)
    y_lv = (0.3 * np.abs(W_ctrl @ gene_load) + rng.normal(0.0, 0.15, size=(n_perts, n_genes))).astype(np.float32)

    x_pca = (W_ctrl @ rng.normal(0, 0.5, size=(n_lat, 24)) + rng.normal(0, 0.08, size=(n_perts, 24))).astype(np.float32)
    x_coexp = (W_ctrl @ rng.normal(0, 0.5, size=(n_lat, 32)) + rng.normal(0, 0.06, size=(n_perts, 32))).astype(np.float32)
    coreg = (W_ctrl @ gene_load + rng.normal(0, 0.15, size=(n_perts, n_genes))).astype(np.float32)

    names = [f"GENE_{i:04d}" for i in range(n_perts)]
    gene_syms = [f"G_{j:03d}" for j in range(n_genes)]
    M_aop, _, _ = build_control_aop_basis(gene_syms, ctrl_corr, n_modules=10, seed=seed)
    mie = coreg @ M_aop
    ids = hash_target_names(names)
    cis = np.full(n_perts, -1, dtype=np.int64)
    return dict(
        ids=ids, y=y_true, y_lv=y_lv, cis=cis, M_aop=M_aop, mie=mie,
        x_pca=x_pca, x_coexp=x_coexp, coreg=coreg,
    )


def run_synthetic(backbone: str, seed: int, epochs: int, device: str) -> dict:
    t0 = time.time()
    d = make_synthetic_dataset(seed=seed)
    tr, inner, outer, test = make_sealed_split(d["ids"], seed=seed)
    rkhs_specs = [("ctrl_pca", d["x_pca"], None), ("coexp", d["x_coexp"], None)]
    neural_fields = {"ctrl": d["x_pca"], "coexp": d["x_coexp"]}
    out = fit_magaop_v2(
        rkhs_specs=rkhs_specs,
        neural_fields=neural_fields,
        coreg_list=[d["coreg"]],
        M_aop=d["M_aop"],
        mie_ctrl=d["mie"],
        y_all=d["y"],
        y_lv_all=d["y_lv"],
        cis_all=d["cis"],
        tr=tr,
        inner=inner,
        outer=outer,
        backbone=backbone,
        seed=seed,
        neural_epochs=epochs,
        device=device,
    )
    summary = {}
    for key in ("neural_e2e", "precision_e2e", "precision_corsi", "pareto_e2e", "pareto_corsi"):
        m = per_target_metrics(out[key][test], d["y"][test], d["cis"][test])
        pds = compute_pds(out[key][test], d["y"][test], d["cis"][test])
        summary[key] = dict(
            dPCC=round(float(m[:, 0].mean()), 5),
            MAE=round(float(m[:, 1].mean()), 5),
            PDS=round(float(pds.mean()), 5),
        )
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    summary["backbone"] = backbone
    summary["corsi_precision_promoted"] = out["corsi_precision"]["promoted"]
    return summary


def run_k562(data_dir: Path, backbone: str, seed: int, epochs: int, device: str) -> dict:
    t0 = time.time()
    v2 = np.load(data_dir / "k562_rich_features_v2.npz", allow_pickle=True)
    v4b = np.load(data_dir / "k562_v4b_multiscale_id.npz", allow_pickle=True)
    ids, y, y_lv, cis = v2["ids"], v2["y"], v2["y_logvar"], v2["cis"]
    tr, inner, outer, test = make_sealed_split(ids, seed=seed)

    rkhs_specs = [
        ("coexp_res12", v4b["res_coexp12"], v4b["res_K_ppr12"]),
        ("coexp_res25", v4b["res_coexp25"], v4b["res_K_ppr25"]),
        ("coexp_res45", v4b["res_coexp45"], v4b["res_K_ppr45"]),
        ("coexp_wb12",  v4b["wb_coexp12"],  v4b["wb_K_ppr12"]),
        ("coexp_wb25",  v4b["wb_coexp25"],  v4b["wb_K_ppr25"]),
        ("coexp_wb45",  v4b["wb_coexp45"],  v4b["wb_K_ppr45"]),
        ("ctrl_wb",     v4b["wb_pca96"],    v4b["wb_K_pos02"]),
        ("ctrl_res",    v4b["res_pca96"],   v4b["res_K_pos02"]),
    ]
    neural_fields = {
        "coexp_res": v4b["res_coexp25"],
        "coexp_wb":  v4b["wb_coexp25"],
        "ctrl_res":  v4b["res_pca96"],
        "ctrl_wb":   v4b["wb_pca96"],
    }
    coreg_list = [v4b["wb_coreg512"], v4b["wb_coreg512_diff"], v4b["res_coreg512"], v4b["res_coreg512_diff"]]
    out = fit_magaop_v2(
        rkhs_specs=rkhs_specs,
        neural_fields=neural_fields,
        coreg_list=coreg_list,
        M_aop=v4b["M_aop32"],
        mie_ctrl=v4b["mie_4ch"],
        y_all=y,
        y_lv_all=y_lv,
        cis_all=cis,
        tr=tr,
        inner=inner,
        outer=outer,
        backbone=backbone,
        seed=seed,
        neural_epochs=epochs,
        device=device,
    )
    summary = {}
    for key in ("neural_e2e", "neural_high_pds", "precision_e2e", "precision_corsi", "pareto_e2e", "pareto_corsi"):
        m = per_target_metrics(out[key][test], y[test], cis[test])
        pds = compute_pds(out[key][test], y[test], cis[test])
        summary[key] = dict(
            dPCC=round(float(m[:, 0].mean()), 5),
            MAE=round(float(m[:, 1].mean()), 5),
            Sign=round(float(m[:, 2].mean()), 5),
            Jacc50=round(float(m[:, 4].mean()), 5),
            PDS=round(float(pds.mean()), 5),
        )
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    summary["backbone"] = backbone
    summary["corsi_precision"] = out["corsi_precision"]
    summary["corsi_pareto"] = out["corsi_pareto"]
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MagAOP-Cell v2 benchmark (synthetic CPU or Replogle K562).")
    ap.add_argument("--synthetic", action="store_true", help="Run fast self-contained synthetic CPU benchmark.")
    ap.add_argument("--data-dir", type=Path, default=None, help="Directory with prepared K562 .npz caches.")
    ap.add_argument("--backbone", choices=("vae", "gnn", "transformer", "flow_ode"), default="vae")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.synthetic:
        ep = args.epochs if args.epochs is not None else 25
        res = run_synthetic(args.backbone, args.seed, ep, args.device)
    else:
        if args.data_dir is None:
            ap.error("Provide either --synthetic or --data-dir PATH.")
        ep = args.epochs if args.epochs is not None else 95
        res = run_k562(args.data_dir, args.backbone, args.seed, ep, args.device)

    text = json.dumps(res, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

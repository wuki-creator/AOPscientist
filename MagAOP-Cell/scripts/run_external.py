"""Frozen-protocol cross-validated benchmark of MagAOP-Cell against reference baselines.

Every perturbation is held out exactly once (hash-ordered K-fold over perturbations). The MagAOP-Cell
code path and all of its constants are frozen (see `magaop_cell/FROZEN.json`); nothing is tuned on
the external datasets. Baselines receive the same control-derived inputs.

Example:
  python scripts/run_external.py --targets data/norman_targets.npz --features data/norman_features.npz \
      --name norman --out results/ext_norman.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from magaop_cell.baselines import additive_combo_baseline, mean_baseline, ridge_loo
from magaop_cell.metrics import compute_pds, extended_metrics, make_cv_split, per_target_metrics
from magaop_cell.trainer import fit_magaop_v2

MAGAOP_KEYS = ("precision_corsi", "pareto_corsi", "neural_e2e")


def score(methods: dict, y, ref_mean, cis, fold_of) -> dict:
    """Per-perturbation metrics for every method (PDS ranks perturbations within their own test fold)."""
    per_target = {}
    for k, p in methods.items():
        m = extended_metrics(p, y, ref_mean, cis)
        m["mae"] = per_target_metrics(p, y, cis)[:, 1]
        m["pds"] = np.zeros(len(y))
        for fold in np.unique(fold_of):
            idx = np.flatnonzero(fold_of == fold)
            m["pds"][idx] = compute_pds(p[idx], y[idx], cis[idx])
        per_target[k] = m
    return per_target


def summarise(per_target: dict, seen: np.ndarray) -> tuple[dict, dict]:
    mean = lambda m, mask=slice(None): {mk: round(float(v[mask].mean()), 5) for mk, v in m.items()}
    summary = {k: mean(m) for k, m in per_target.items()}
    groups = {}
    if (seen >= 0).any():
        for g, mask in {"single": seen < 0, "combo_seen0": seen == 0, "combo_seen1": seen == 1,
                        "combo_seen2": seen == 2}.items():
            if mask.any():
                groups[g] = dict(n=int(mask.sum()), **{k: mean(m, mask) for k, m in per_target.items()})
    return summary, groups


def load(targets: Path, features: Path, extra: Path | None):
    t = np.load(targets, allow_pickle=True)
    f = np.load(features, allow_pickle=True)
    keep = np.arange(len(t["names"]))
    ex = None
    if extra is not None:
        e = np.load(extra, allow_pickle=True)
        pos = {str(n): i for i, n in enumerate(e["names"])}
        keep = np.array([i for i, n in enumerate(t["names"]) if str(n) in pos])
        ex = np.stack([e["embedding"][pos[str(t["names"][i])]] for i in keep]).astype(np.float32)
    def sub(k, a):
        return a[keep][:, keep] if "_K_" in k else a[keep]

    T = {k: t[k][keep] for k in ("ids", "names", "y", "y_logvar", "cis")}
    F = {k: (sub(k, f[k]) if k.startswith(("res_", "wb_")) or k == "mie_4ch" else f[k]) for k in f.files}
    return T, F, ex


def fit_fold(T, F, ex, tr, inner, outer, seed, epochs, device):
    rkhs = [
        *((f"coexp_res{k}", F[f"res_coexp{k}"], F[f"res_K_ppr{k}"]) for k in (12, 25, 45)),
        *((f"coexp_wb{k}", F[f"wb_coexp{k}"], F[f"wb_K_ppr{k}"]) for k in (12, 25, 45)),
        ("ctrl_wb", F["wb_pca96"], F["wb_K_pos02"]),
        ("ctrl_res", F["res_pca96"], F["res_K_pos02"]),
    ]
    neural = {"coexp_res": F["res_coexp25"], "coexp_wb": F["wb_coexp25"],
              "ctrl_res": F["res_pca96"], "ctrl_wb": F["wb_pca96"]}
    if ex is not None:
        rkhs.append(("transfer", ex, None))
        neural["transfer"] = ex
    coreg = [F["wb_coreg512"], F["wb_coreg512_diff"], F["res_coreg512"], F["res_coreg512_diff"]]
    return fit_magaop_v2(
        rkhs_specs=rkhs, neural_fields=neural, coreg_list=coreg, M_aop=F["M_aop32"], mie_ctrl=F["mie_4ch"],
        y_all=T["y"], y_lv_all=T["y_logvar"], cis_all=T["cis"], tr=tr, inner=inner, outer=outer,
        backbone="vae", seed=seed, neural_epochs=epochs, device=device,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--extra-field", type=Path, default=None, help="npz(names, embedding) transfer field")
    ap.add_argument("--subset-only", action="store_true",
                    help="restrict to perturbations present in --extra-field but do not use it as input (control arm)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=95)
    ap.add_argument("--sep", default="_")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    T, F, ex = load(args.targets, args.features, args.extra_field)
    if args.subset_only:
        ex = None
    y, cis, names = T["y"].astype(np.float64), T["cis"], T["names"]
    N, G = y.shape
    lin_X = np.concatenate([F["wb_pca96"], F["res_pca96"], F["wb_coexp25"], F["res_coexp25"]], 1)

    methods: dict[str, np.ndarray] = {}
    fold_of = np.full(N, -1)
    ref_mean = np.zeros((N, G))
    seen = np.full(N, -1)
    info = []
    for fold in range(args.folds):
        tr, inner, outer, test = make_cv_split(T["ids"], fold, args.folds)
        fold_of[test] = fold
        ref_mean[test] = y[tr].mean(0)
        preds = {"mean": mean_baseline(y, tr), "linear": ridge_loo(lin_X, y, tr)[0]}
        if ex is not None:
            preds["linear_transfer"] = ridge_loo(ex, y, tr)[0]
        if any(args.sep in str(n) for n in names):
            preds["additive"], s = additive_combo_baseline(names, y, tr, preds["linear"], sep=args.sep)
            seen[test] = s[test]
        out = fit_fold(T, F, ex, tr, inner, outer, seed=fold, epochs=args.epochs, device=args.device)
        for k in MAGAOP_KEYS:
            preds[f"magaop_{k}"] = out[k]
        info.append(dict(fold=fold, n_tr=len(tr), n_test=len(test), corsi=out["corsi_precision"],
                         gamma=out["gamma_precision"]))
        for k, p in preds.items():
            methods.setdefault(k, np.zeros((N, G)))[test] = p[test]
        print(f"[{args.name}] fold {fold} done {time.time() - t0:.0f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(args.out.with_suffix("")) + "_preds.npz", names=names, y=y, fold=fold_of,
                        ref_mean=ref_mean, cis=cis, seen=seen, **methods)
    per_target = score(methods, y, ref_mean, cis, fold_of)
    summary, groups = summarise(per_target, seen)
    res = dict(dataset=args.name, n_perturbations=int(N), n_genes=int(G), folds=args.folds, epochs=args.epochs,
               transfer_field=str(args.extra_field) if args.extra_field else None,
               summary=summary, groups=groups, folds_info=info, sec=round(time.time() - t0, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    np.savez_compressed(args.out.with_suffix(".npz"), names=names, fold=fold_of, seen=seen,
                        **{f"{k}__{mk}": v for k, m in per_target.items() for mk, v in m.items()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Paired per-perturbation statistics for the cross-validated benchmarks (unit of analysis = perturbation).

For each dataset, compares the pre-specified primary output (MagAOP-Cell `precision_corsi`) with every
baseline on every metric: mean paired difference, 95% bootstrap CI (10,000 resamples of perturbations),
two-sided Wilcoxon signed-rank p-value and Holm-adjusted p-value across all tests of the dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PRIMARY = "magaop_precision_corsi"
METRICS = ("pearson_delta", "pearson_delta_de", "centered_pearson", "direction_de", "pds", "mse")
LOWER_IS_BETTER = {"mse", "mae"}


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def analyse(npz: Path, n_boot: int = 10000, seed: int = 0) -> dict:
    d = np.load(npz, allow_pickle=True)
    methods = sorted({k.split("__")[0] for k in d.files if "__" in k})
    baselines = [m for m in methods if not m.startswith("magaop_")]
    rng = np.random.default_rng(seed)
    rows = []
    for b in baselines:
        for met in METRICS:
            a, c = d[f"{PRIMARY}__{met}"], d[f"{b}__{met}"]
            diff = (c - a) if met in LOWER_IS_BETTER else (a - c)  # positive = MagAOP better
            ok = np.isfinite(diff)
            diff = diff[ok]
            boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(1)
            p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            rows.append(dict(baseline=b, metric=met, n=int(len(diff)), mean_gain=float(diff.mean()),
                             ci95=[float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                             win_rate=float(np.mean(diff > 0)), p=p))
    adj = holm(np.array([r["p"] for r in rows]))
    for r, q in zip(rows, adj):
        r["p_holm"] = float(q)
    return dict(source=npz.name, primary=PRIMARY, tests=rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = {p.stem: analyse(p) for p in args.npz}
    args.out.write_text(json.dumps(res, indent=2))
    for name, r in res.items():
        print(f"== {name}")
        for t in r["tests"]:
            print(f"  vs {t['baseline']:16s} {t['metric']:17s} gain={t['mean_gain']:+.4f} "
                  f"CI=[{t['ci95'][0]:+.4f},{t['ci95'][1]:+.4f}] win={t['win_rate']:.2f} p_holm={t['p_holm']:.2e}")


if __name__ == "__main__":
    main()

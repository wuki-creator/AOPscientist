"""Merge an external method's fold predictions (e.g. official GEARS) into a CV result and re-score.

Because GEARS can only represent perturbations whose genes are in its GO graph, all methods are re-scored
on the perturbations covered by the external method so that comparisons stay paired.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from magaop_cell.baselines import additive_combo_baseline
from run_external import score, summarise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, required=True, help="cv_<name>_preds.npz from run_external.py")
    ap.add_argument("--method", required=True)
    ap.add_argument("--fold-files", type=Path, nargs="+", required=True)
    ap.add_argument("--sep", default="_")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    P = np.load(args.preds, allow_pickle=True)
    base = {"names", "y", "fold", "ref_mean", "cis", "seen"}
    methods = {k: P[k] for k in P.files if k not in base}
    names, y, fold, ref, cis = P["names"], P["y"], P["fold"], P["ref_mean"], P["cis"]
    ext = np.full_like(y, np.nan)
    for f in args.fold_files:
        d = np.load(f)
        ext[d["test"]] = d["pred"][d["test"]]
    cov = np.isfinite(ext).all(1)
    methods[args.method] = np.where(cov[:, None], ext, 0.0)

    seen = np.full(len(names), -1)
    if any(args.sep in str(n) for n in names):
        for k in np.unique(fold):
            te = np.flatnonzero(fold == k)
            _, s = additive_combo_baseline(names, y, np.flatnonzero(fold != k), y, sep=args.sep)
            seen[te] = s[te]

    idx = np.flatnonzero(cov)
    sub = {k: v[idx] for k, v in methods.items()}
    per = score(sub, y[idx], ref[idx], cis[idx], fold[idx])
    summary, groups = summarise(per, seen[idx])
    res = dict(source=args.preds.name, external_method=args.method, n_total=int(len(names)),
               n_covered=int(cov.sum()), summary=summary, groups=groups)
    args.out.write_text(json.dumps(res, indent=2))
    np.savez_compressed(args.out.with_suffix(".npz"), names=names[idx], fold=fold[idx], seen=seen[idx],
                        **{f"{k}__{mk}": v for k, m in per.items() for mk, v in m.items()})
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()

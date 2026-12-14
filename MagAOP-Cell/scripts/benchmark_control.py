"""Cross-fit single-target perturbation responses from a prepare_control.py cache."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import scipy

# Use the standalone numerical modules without requiring the neural backend.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magaop_cell"))
import control_stack
import metrics
import ontology

SCORES = ("pcc", "centered", "mae", "mse")


def partitions(ids, k=5):
    ids = np.asarray(ids)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or not 2 <= k <= len(ids):
        raise ValueError("Expected unique target hashes and at least one target per fold")
    order = np.argsort(ids)
    for j in range(k):
        yield order[np.arange(len(order)) % k != j], order[j::k]


def scores(pred, actual, cis, ref):
    # A constant (mean-only) centered predictor has undefined correlation.
    m = metrics.per_target_metrics(pred, actual, cis)
    centered = metrics.per_target_metrics(pred - ref, actual - ref, cis)[:, 0]
    return np.stack([m[:, 0], centered, m[:, 1], m[:, 3]], axis=1)


def interval(diff, groups=None, repeats=10000):
    rng = np.random.default_rng(20261214)
    if groups is None:
        groups = np.arange(len(diff))
    _, index, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.zeros((len(sizes), diff.shape[1]))
    np.add.at(sums, index, diff)
    means = []
    for start in range(0, repeats, 100):
        ix = rng.integers(0, len(sizes), size=(min(100, repeats - start), len(sizes)))
        means.extend(sums[ix].sum(1) / sizes[ix].sum(1)[:, None])
    return np.quantile(means, [0.025, 0.975], axis=0).T


def summarize(all_scores, folds, groups=None):
    result = {}
    for method, values in all_scores.items():
        result[method] = {key: float(x) for key, x in zip(SCORES, values.mean(0))}
        if method == "mean":
            result[method]["centered"] = None
    comparisons = {}
    for method in ("ridge", "linear_stack", "permuted"):
        diff = all_scores["stack"] - all_scores[method]
        ci = interval(diff, groups)
        comparisons[method] = {
            key: dict(delta=float(diff[:, j].mean()), interval=ci[j].tolist(),
                      folds=[float(diff[folds == k, j].mean()) for k in np.unique(folds)])
            for j, key in enumerate(SCORES)}
    return dict(means=result, stack_minus=comparisons)


def evaluate(cache, out, save_predictions=False, go_dir=None, grouped=False, go_only=False):
    with np.load(cache, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        ids, cis, y, truth, n, n_eval = (d[k] for k in ("ids", "cis", "y", "truth", "n", "n_eval"))
        kernels = {k: d[k] for k in ("within", "adjusted")}
    if (grouped or go_only) and go_dir is None:
        raise ValueError("Grouped and annotation-only analyses require --go-dir")
    components = np.arange(len(ids))
    splits = list(partitions(ids))
    if go_dir is not None:
        go, meta["ontology"] = ontology.gene_kernel(ids, go_dir)
        if grouped:
            splits, components = ontology.component_folds(ids, go)
            meta.update(threshold=0.5, components=len(np.unique(components)),
                        largest_group=int(np.bincount(components).max()))
        if go_only:
            kernels = {"ontology": go}
        else:
            context = (kernels["within"] + kernels["adjusted"]) / 2
            kernels.update(ontology=go, combined=(context + go) / 2)
    meta["views"] = sorted(kernels)
    shifted = bool(meta["test_batches"])
    eligible = n_eval >= (10 if shifted else 1)
    out.parent.mkdir(exist_ok=True, parents=True)
    all_scores, fits, evaluated, fold_ids = {}, [], [], []
    for fold, (train, test) in enumerate(splits):
        query = test[eligible[test]]
        if not len(query):
            raise ValueError("No measurable held-out targets in fold")
        # Fit cannot read evaluation labels or the responses of query targets.
        pred, fit = control_stack.fit_stack(kernels, train, query, y[train], cis[train])
        pred["permuted"] = np.random.default_rng(1103 + fold).permutation(pred["stack"])
        fits.append(dict(fold=fold, n_train=len(train), n_test=len(query), **fit))
        if go_dir is not None:
            fits[-1]["max_similarity"] = float(go[np.ix_(train, query)].max())
        if save_predictions:
            np.savez_compressed(f"{out}.fold{fold}.npz", ids=ids[query], y=truth[query], cis=cis[query], **pred)
        for key, p in pred.items():
            s = scores(p, truth[query], cis[query], pred["mean"][0])
            if not np.isfinite(s).all():
                raise ValueError("Nonfinite score")
            all_scores.setdefault(key, []).append(s)
        evaluated.extend(query)
        fold_ids.extend([fold] * len(query))
        print("fold", fold, "targets", len(query), "PCC", all_scores["stack"][-1][:, 0].mean(), flush=True)
    if sorted(evaluated) != np.flatnonzero(eligible).tolist():
        raise RuntimeError("Cross-validation coverage error")
    all_scores = {key: np.vstack(s) for key, s in all_scores.items()}
    with open(f"{out}.csv", "w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        columns = [(k, j) for k in all_scores for j in range(len(SCORES))
                   if not (k == "mean" and SCORES[j] == "centered")]
        writer.writerow(["target_sha256", "fold", "n_evaluation", "cis_masked", "group"]
                        + [f"{k}_{SCORES[j]}" for k, j in columns])
        for i, row in enumerate(evaluated):
            writer.writerow([ids[row], fold_ids[i], n_eval[row], int(cis[row] >= 0), components[row]]
                            + [f"{all_scores[k][i, j]:.10g}" for k, j in columns])
    files = [Path(m.__file__) for m in (control_stack, metrics, ontology)] + [Path(__file__), Path(f"{out}.csv")]
    report = dict(source=meta, numpy=np.__version__, scipy=scipy.__version__,
                  hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  scored=len(evaluated), scored_cells=int(n_eval[evaluated].sum()), fits=fits,
                  **summarize(all_scores, np.array(fold_ids), components[evaluated] if grouped else None))
    Path(f"{out}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(report["means"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path, help="Output prefix for the CSV and JSON report")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--go-dir", type=Path, help="Folder of three Enrichr GO 2021 GMT files")
    parser.add_argument("--grouped", action="store_true", help="Keep GO-connected components together")
    parser.add_argument("--go-only", action="store_true", help="Omit both control kernels")
    opts = parser.parse_args()
    evaluate(opts.cache, opts.out, opts.save_predictions, opts.go_dir, opts.grouped, opts.go_only)

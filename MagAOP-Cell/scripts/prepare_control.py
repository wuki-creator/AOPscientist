"""Stream dense scPerturb counts and keep evaluation batches out of predictor construction."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

MD5 = {"k562": "d8cba17576d1a8afc0f7d71b79cad0f7", "rpe1": "cc7f1ec50aeb3a3e1b4a6cfa713d80fa"}


def column(node):
    if isinstance(node, h5py.Group):
        codes = node["codes"][:]
        if (codes < 0).any():
            raise ValueError(f"Missing labels in {node.name}")
        return column(node["categories"])[codes]
    return node.asstr()[:] if node.dtype.kind in "OS" else node[:]


def normalize(x):
    x = np.asarray(x, np.float32)
    lib = x.sum(1)
    if (not np.isfinite(x).all() or x.min() < 0 or (lib <= 0).any()
            or not np.array_equal(x, np.rint(x))):
        raise ValueError("Expected nonnegative integer counts and nonempty libraries")
    x *= (1e4 / lib)[:, None]
    return np.log1p(x, out=x), lib


def gram(x):
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x @ x.T


def views(x, batch, lib, genes, idx):
    """Within-batch and nuisance-adjusted target-to-transcriptome correlations."""
    mt = np.char.startswith(genes, "MT-")
    cov = np.column_stack((np.log1p(lib), np.log1p((x > 0).sum(1)),
                           x[:, mt].mean(1) if mt.any() else np.zeros(len(x))))
    wb = np.empty_like(x)
    residual = np.empty_like(x)
    for b in np.unique(batch):
        take = batch == b
        wb[take] = x[take] - x[take].mean(0)
        design = cov[take] - cov[take].mean(0)
        beta = np.linalg.solve(design.T @ design + 1e-3 * np.eye(3), design.T @ wb[take])
        residual[take] = wb[take] - design @ beta if take.sum() >= 12 else wb[take]
    out = {}
    for name, z in (("within", wb), ("adjusted", residual)):
        z /= np.maximum(np.linalg.norm(z, axis=0), 1e-6)
        corr = z[:, idx].T @ z
        corr[np.arange(len(idx)), idx] = 0
        out[name] = gram(corr.astype(np.float64))
    return out


def build(f, holdout=0, panel=512, min_cells=20):
    X = f["X"]
    if not isinstance(X, h5py.Dataset):
        raise ValueError("This reader requires dense H5AD counts")
    keys = f["var"]
    gene_key = next(k for k in ("gene_name", "gene_symbol", "_index") if k in keys)
    genes = np.asarray(column(keys[gene_key]), dtype=str)
    labels = np.asarray(column(f["obs/perturbation"]), dtype=str)
    ctrl = np.isin(np.char.lower(labels), ["control", "non-targeting", "ntc", "ctrl"])
    names, target = np.unique(labels, return_inverse=True)
    batches, batch = np.unique(column(f["obs/batch"]), return_inverse=True)
    batch, target = batch.ravel(), target.ravel()
    if not 0 <= holdout < len(batches) or not 1 < panel <= len(genes):
        raise ValueError("Invalid holdout or readout count")
    if len(np.unique(batch[ctrl])) != len(batches):
        raise ValueError("Each batch needs its own matched controls")
    if len(set(genes)) != len(genes):
        raise ValueError("Resolve duplicate gene symbols before benchmarking")
    train = batch < len(batches) - holdout
    fit_ctrl = ctrl & train
    size = X.chunks[0] if X.chunks else 1024
    chunks = [slice(i, i + size) for i in range(0, len(labels), size)]
    cells, libs = [], []
    for sl in chunks:
        if fit_ctrl[sl].any():
            part, lib = normalize(X[sl][fit_ctrl[sl]])
            cells.append(part)
            libs.append(lib)
    x = np.vstack(cells)
    del cells
    var = x.var(0, dtype=np.float64)
    top = np.argsort(-var, kind="stable")[:panel]
    by_name = {n: i for i, n in enumerate(genes) if n and var[i] > 1e-8}
    counts = np.bincount(target[train & ~ctrl], minlength=len(names))
    rows = [i for i, n in enumerate(names) if n in by_name and counts[i] >= min_cells]
    idx = np.array([by_name[names[i]] for i in rows], dtype=int)
    if len(idx) < 10:
        raise ValueError("Too few eligible targets")
    readouts = {g: i for i, g in enumerate(top)}
    cis = np.array([readouts.get(g, -1) for g in idx])
    data = views(x, batch[fit_ctrl], np.concatenate(libs), genes, idx)
    del x
    # Only this second pass needs evaluation controls, to define the observed response.
    values = np.empty((len(labels), panel), dtype=np.float32)
    for sl in chunks:
        values[sl] = normalize(X[sl])[0][:, top]
    reference = np.stack([values[ctrl & (batch == b)].mean(0, dtype=np.float64)
                          for b in range(len(batches))])

    def aggregate(mask):
        n = np.bincount(target[mask], minlength=len(names))[rows]
        total = np.zeros((len(names), panel), dtype=np.float64)
        for sl in chunks:
            use = mask[sl]
            np.add.at(total, target[sl][use], values[sl][use] - reference[batch[sl][use]])
        return total[rows] / np.maximum(1, n[:, None]), n

    y, n = aggregate(train & ~ctrl)
    truth, n_eval = aggregate(~train & ~ctrl) if holdout else (y, n)
    ids = np.array([hashlib.sha256(("rsi-k562-v1|" + s).encode()).hexdigest() for s in names[rows]])
    meta = dict(cells=len(labels), genes=len(genes), batches=len(batches),
                train_controls=int(fit_ctrl.sum()), controls=int(ctrl.sum()),
                panel=panel, candidates=len(names[~np.isin(names, labels[ctrl])]),
                train_cells=int(n.sum()), min_cells=min_cells, eligible=len(rows),
                test_batches=batches[-holdout:].tolist() if holdout else [],
                cis_masked=int((cis >= 0).sum()))
    return dict(**data, ids=ids, cis=cis, y=y, truth=truth, n=n, n_eval=n_eval,
                readouts=genes[top]), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--screen", choices=MD5, required=True)
    parser.add_argument("--holdout", type=int, default=0)
    args = parser.parse_args()
    digest = hashlib.md5()
    with args.source.open("rb") as raw:
        for chunk in iter(lambda: raw.read(2**22), b""):
            digest.update(chunk)
    if digest.hexdigest() != MD5[args.screen]:
        raise ValueError("Unexpected scPerturb file checksum")
    with h5py.File(args.source, "r") as f:
        data, meta = build(f, args.holdout)
    meta.update(screen=args.screen, md5=digest.hexdigest(), h5py=h5py.__version__,
                numpy=np.__version__, builder=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.out, **data, meta=json.dumps(meta))
    print(meta)


if __name__ == "__main__":
    main()

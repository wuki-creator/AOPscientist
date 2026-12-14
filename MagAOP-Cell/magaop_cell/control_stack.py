"""Target-wise kernel stacking for MagAOP-Cell. Only training responses enter fit_stack."""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

PENALTIES = (0.03, 0.3, 3.0, 30.0, 300.0)


def press_path(kernel, cross, y, penalties=PENALTIES):
    """Yield (penalty, LOO predictions, query predictions) for KRR with a free intercept.

    For each fixed kernel and penalty, P = H (H K H + lambda I)^(-1) H,
    where H centers across training targets. Residuals under deletion are (P y)_i / P_ii.
    Neither the final selected model nor the learned stack is itself a LOO prediction.
    """
    k, cross, y = (np.asarray(a, dtype=np.float64) for a in (kernel, cross, y))
    n = len(y)
    if n < 2 or k.shape != (n, n) or cross.ndim != 2 or cross.shape[1] != n or y.ndim != 2:
        raise ValueError("Incompatible kernel, query or response shape")
    if not all(np.isfinite(a).all() for a in (k, cross, y)):
        raise ValueError("Nonfinite training or query values")
    if not np.allclose(k, k.T, atol=1e-8):
        raise ValueError("Asymmetric training kernel")
    center = k.mean(0)
    kc = k - center
    kc -= kc.mean(1, keepdims=True)
    vals, vec = np.linalg.eigh(kc)
    if vals.min() < -1e-6 * max(1.0, vals.max()):
        raise ValueError("Indefinite centered kernel")
    vals = vals.clip(min=0)
    vec -= vec.mean(0)
    squares, projected = vec * vec, vec.T @ y
    for lam in penalties:
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("Penalties must be positive and finite")
        inv = 1.0 / (vals + lam)
        alpha = vec @ (inv[:, None] * projected)
        deleted = y - alpha / (squares @ inv)[:, None]
        yield lam, deleted, y.mean(0) + (cross - center) @ alpha


def _mix(design, outcome, query, mean):
    # Normalize the columns so the shrinkage cost is comparable across kernel scales.
    a = np.column_stack(design)
    norm = np.maximum(np.linalg.norm(a, axis=0), 1e-12)
    a /= norm
    gram = a.T @ a + 1e-3 * np.eye(len(norm))
    root = np.linalg.cholesky(gram)
    scaled, _ = nnls(root.T, np.linalg.solve(root, a.T @ outcome))
    weights = scaled / norm
    return mean + np.tensordot(weights, np.asarray(query), axes=1), weights


def fit_stack(views, train, query, responses, cis, penalties=PENALTIES):
    """Fit using only rows aligned to train, with kernels indexed by global target ID.

    Returns predictions in query order, selected ridge hyperparameters and stack weights.
    Direct target coordinates are excluded from selection and stacking losses.
    """
    train, query = np.asarray(train), np.asarray(query)
    y = np.asarray(responses, dtype=np.float64)
    cis = np.asarray(cis)
    n = len(train)
    if n < 3 or y.ndim != 2 or len(y) != n or y.shape[1] < 2 or cis.shape != (n,):
        raise ValueError("Supply one response and cis index per training target")
    if cis.dtype.kind not in "iu" or (cis < -1).any() or (cis >= y.shape[1]).any():
        raise ValueError("Invalid cis indices")
    if not views or not len(query) or not len(penalties):
        raise ValueError("Empty kernels, query or penalty path")
    ids = np.r_[train, query]
    if ids.dtype.kind not in "iu" or ids.ndim != 1 or ids.min() < 0 or len(np.unique(ids)) != len(ids):
        raise ValueError("Target indices must be distinct and nonnegative")
    g = len(next(iter(views.values())))
    if ids.max() >= g or any(k.shape != (g, g) for k in views.values()):
        raise ValueError("Kernels do not align with target indices")
    valid = np.arange(y.shape[1])[None, :] != cis[:, None]
    mean = y.mean(0)
    deleted_mean = (y.sum(0) - y) / (n - 1)
    outcome = (y - deleted_mean)[valid]
    predictions = {"mean": np.broadcast_to(mean, (len(query), len(mean)))}
    design, outputs, labels, linear = [], [], [], []
    best = np.inf
    info = {}
    for name, k in sorted(views.items()):
        block = k[np.ix_(ids, train)]
        if name == "within":
            neighbors = np.argsort(-block[n:], axis=1, kind="stable")[:, :min(10, n)]
            predictions["neighbors"] = y[neighbors].mean(1)
        for form, matrix in (("linear", block), ("square", block ** 2),
                             ("radial", np.exp(4 * (block - 1)))):
            # Fit one regularization path per fixed similarity function.
            for lam, loo, pred in press_path(matrix[:n], matrix[n:], y, penalties):
                label = f"{name}/{form}/{lam:g}"
                if form == "linear":
                    linear.append(len(labels))
                    loss = np.mean(np.square((loo - y)[valid]))
                    if loss < best:
                        best = loss
                        info["ridge"] = label
                        predictions["ridge"] = pred
                design.append((loo - deleted_mean)[valid])
                outputs.append(pred - mean)
                labels.append(label)

    for key, subset in (("linear_stack", linear), ("stack", list(range(len(labels))))):
        predictions[key], weights = _mix([design[j] for j in subset], outcome,
                                         [outputs[j] for j in subset], mean)
        info[key] = {labels[j]: float(w) for j, w in zip(subset, weights)}
    return predictions, info

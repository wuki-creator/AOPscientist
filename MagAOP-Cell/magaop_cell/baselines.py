"""Reference baselines used in the external validation (all fitted on the training split only)."""
from __future__ import annotations

import numpy as np


def mean_baseline(y: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """Predict the average training perturbation effect for every perturbation."""
    return np.repeat(y[tr].mean(axis=0, keepdims=True), len(y), axis=0)


def ridge_loo(X: np.ndarray, y: np.ndarray, tr: np.ndarray,
              lams: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)) -> tuple[np.ndarray, float]:
    """Linear (ridge) map from a perturbation embedding to its effect; lambda chosen by exact LOO on `tr`.

    This reference implementation uses the supplied embedding and an unpenalized intercept.
    """
    if len(tr) < 2 or not len(lams) or any(not np.isfinite(a) or a <= 0 for a in lams):
        raise ValueError("Need at least two training rows and finite positive penalties")
    X, Y_train = np.asarray(X, np.float64), np.asarray(y[tr], np.float64)
    mu_x, mu_y = X[tr].mean(0), Y_train.mean(0)
    Xc, Yc = X - mu_x, Y_train - mu_y
    Xt = Xc[tr]
    U, s, Vt = np.linalg.svd(Xt, full_matrices=False)
    UtY = U.T @ Yc
    best = (np.inf, None)
    for lam in lams:
        d = s ** 2 / (s ** 2 + lam)
        fit = U @ (d[:, None] * UtY)
        # Centering fits an intercept. Its leverage must be deleted along with each row.
        h = 1.0 / len(tr) + np.sum(U ** 2 * d[None, :], axis=1)
        loo = (Yc - fit) / np.maximum(1.0 - h, np.finfo(float).eps)[:, None]
        mse = float(np.mean(loo ** 2))
        if mse < best[0]:
            best = (mse, lam)
    lam = best[1]
    W = Vt.T @ ((s / (s ** 2 + lam))[:, None] * UtY)
    return mu_y + Xc @ W, float(lam)


def additive_combo_baseline(names: np.ndarray, y: np.ndarray, tr: np.ndarray, fallback: np.ndarray,
                            sep: str = "_") -> tuple[np.ndarray, np.ndarray]:
    """For A_B perturbations predict y_A + y_B when both single effects are in the training set.

    Returns (prediction, n_seen_singles) where n_seen_singles in {0, 1, 2} for combinations and -1 for singles.
    Unavailable single effects are replaced by the row of `fallback`.
    """
    train_single = {str(names[i]): y[i] for i in tr if sep not in str(names[i])}
    pred, seen = fallback.copy(), np.full(len(names), -1)
    for i, n in enumerate(map(str, names)):
        parts = n.split(sep)
        if len(parts) < 2:
            continue
        got = [train_single.get(p) for p in parts]
        seen[i] = sum(g is not None for g in got)
        if seen[i] == len(parts):
            pred[i] = np.sum(got, axis=0)
    return pred, seen

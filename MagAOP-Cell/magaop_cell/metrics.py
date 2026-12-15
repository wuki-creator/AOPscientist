"""Evaluation metrics and cryptographic split utilities for MagAOP-Cell."""
from __future__ import annotations

import hashlib
import numpy as np
from scipy.spatial.distance import cdist


def make_sealed_split(
    target_ids: np.ndarray,
    seed: int = 0,
    test_frac: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic SHA-256 hash-sorted sealed test split + (inner, outer, tr) partition."""
    order = np.argsort(np.asarray(target_ids))
    n_test = max(1, int(len(order) * test_frac))
    test, rest = order[:n_test], order[n_test:]
    perm = np.random.default_rng(seed).permutation(rest)
    m = max(2, len(perm) // 8)
    return perm[2 * m :], perm[:m], perm[m : 2 * m], test


def hash_target_names(names: list[str], salt: str = "rsi-k562-v1") -> np.ndarray:
    """Create SHA-256 cryptographic keys for perturbation target names."""
    return np.array([hashlib.sha256(f"{salt}|{n}".encode("utf-8")).hexdigest() for n in names])


def per_target_metrics(
    pred: np.ndarray,
    y: np.ndarray,
    cis: np.ndarray | None = None,
    topk_jaccard: int = 50,
) -> np.ndarray:
    """Compute per-target cis-masked [dPCC, MAE, SignAcc, MSE, TopK_Jaccard] of shape (N, 5)."""
    pred, y = np.asarray(pred, dtype=np.float64), np.asarray(y, dtype=np.float64)
    N, G = y.shape
    if N == 0 or G == 0:
        return np.zeros((N, 5), dtype=np.float64)

    valid = np.ones((N, G), dtype=bool)
    if cis is not None:
        cis_a = np.asarray(cis)
        mask = (cis_a >= 0) & (cis_a < G)
        valid[np.flatnonzero(mask), cis_a[mask]] = False

    n = np.maximum(valid.sum(axis=1), 1)
    a = (pred - (pred * valid).sum(axis=1, keepdims=True) / n[:, None]) * valid
    b = (y - (y * valid).sum(axis=1, keepdims=True) / n[:, None]) * valid
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    pcc = np.divide((a * b).sum(axis=1), denom, out=np.zeros(N), where=denom > 1e-12)

    diff = pred - y
    mae = (np.abs(diff) * valid).sum(axis=1) / n
    mse = ((diff ** 2) * valid).sum(axis=1) / n
    nz = (y != 0) & valid
    sign = ((np.sign(pred) == np.sign(y)) & nz).sum(axis=1) / np.maximum(1, nz.sum(axis=1))

    k = min(topk_jaccard, max(1, G - 1))
    jacc = np.zeros(N, dtype=np.float64)
    for i in range(N):
        idx_v = np.flatnonzero(valid[i])
        if len(idx_v):
            kk = min(k, len(idx_v))
            tp = set(idx_v[np.argpartition(-np.abs(pred[i, idx_v]), kk - 1)[:kk]].tolist())
            ty = set(idx_v[np.argpartition(-np.abs(y[i, idx_v]), kk - 1)[:kk]].tolist())
            jacc[i] = len(tp & ty) / len(tp | ty)

    return np.stack([pcc, mae, sign, mse, jacc], axis=1)


def compute_pds(
    pred: np.ndarray,
    y: np.ndarray,
    cis: np.ndarray | None = None,
) -> np.ndarray:
    """VCC 2026 Perturbation Discrimination Score (vectorized cis-masked pairwise L1 rank)."""
    pred, y = np.asarray(pred, dtype=np.float64), np.asarray(y, dtype=np.float64)
    N, G = y.shape
    if N < 2:
        return np.full(N, 0.5, dtype=np.float64)

    D = cdist(pred, y, metric="cityblock")
    denom = np.full(N, float(G), dtype=np.float64)
    if cis is not None:
        cis_a = np.asarray(cis)
        mask = (cis_a >= 0) & (cis_a < G)
        if np.any(mask):
            idx, c = np.flatnonzero(mask), cis_a[mask]
            D[idx] = np.maximum(D[idx] - np.abs(pred[idx, c][:, None] - y[:, c].T), 0.0)
            denom[idx] = max(G - 1.0, 1.0)
    D /= denom[:, None]
    own = np.diag(D)[:, None]
    return ((D > own).sum(axis=1) + 0.5 * ((D == own).sum(axis=1) - 1)) / (N - 1)


def compute_w2_sq(
    pred_mean: np.ndarray,
    true_mean: np.ndarray,
    pred_logvar: np.ndarray,
    true_logvar: np.ndarray,
    ctrl_var: np.ndarray,
) -> float:
    """Diagonal Gaussian Wasserstein-2 squared distance (Theorem 4)."""
    # identical clipping range on both sides (the model head is bounded to [-2, 2] by construction)
    true_std = np.sqrt(ctrl_var[None, :] * np.exp(np.clip(true_logvar, -6.0, 6.0)))
    pred_std = np.sqrt(ctrl_var[None, :] * np.exp(np.clip(pred_logvar, -6.0, 6.0)))
    return float(np.mean((pred_mean - true_mean) ** 2 + (pred_std - true_std) ** 2))


def make_cv_split(
    target_ids: np.ndarray,
    fold: int,
    n_folds: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hash-ordered K-fold split over perturbations: every perturbation is tested exactly once.

    Returns (tr, inner, outer, test); inner/outer are disjoint calibration panels drawn from the
    non-test perturbations with a fold-specific seed.
    """
    order = np.argsort(np.asarray(target_ids))
    test = order[fold::n_folds]
    rest = np.setdiff1d(order, test)
    perm = np.random.default_rng(fold).permutation(rest)
    m = max(2, len(perm) // 8)
    return perm[2 * m :], perm[:m], perm[m : 2 * m], test


def _pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), den, out=np.zeros(len(a)), where=den > 1e-12)


def extended_metrics(
    pred: np.ndarray,
    y: np.ndarray,
    ref_mean: np.ndarray,
    cis: np.ndarray | None = None,
    n_de: int = 20,
) -> dict[str, np.ndarray]:
    """Per-perturbation metrics that are robust to the systematic (average) perturbation effect.

    * ``pearson_delta``      Pearson(pred, y) over all read-out genes (= dPCC, cis gene removed)
    * ``pearson_delta_de``   Pearson over the ``n_de`` genes with the largest |true effect|
    * ``direction_de``       fraction of those genes whose sign is predicted correctly
    * ``centered_pearson``   Pearson(pred - ref_mean, y - ref_mean): the Systema-style score that
                             credits only perturbation-specific signal beyond the training mean
    * ``mse``                mean squared error
    """
    pred, y = np.asarray(pred, np.float64), np.asarray(y, np.float64)
    N, G = y.shape
    valid = np.ones((N, G), dtype=bool)
    if cis is not None:
        c = np.asarray(cis)
        ok = (c >= 0) & (c < G)
        valid[np.flatnonzero(ok), c[ok]] = False
    out = {k: np.zeros(N) for k in ("pearson_delta", "pearson_delta_de", "direction_de", "centered_pearson", "mse")}
    for i in range(N):
        v = valid[i]
        p, t = pred[i, v], y[i, v]
        r = ref_mean[i, v] if np.ndim(ref_mean) == 2 else np.asarray(ref_mean)[v]
        top = np.argsort(-np.abs(t))[: min(n_de, len(t))]
        out["pearson_delta"][i] = _pearson_rows(p[None], t[None])[0]
        out["pearson_delta_de"][i] = _pearson_rows(p[None, top], t[None, top])[0]
        out["direction_de"][i] = float(np.mean(np.sign(p[top]) == np.sign(t[top])))
        out["centered_pearson"][i] = _pearson_rows((p - r)[None], (t - r)[None])[0]
        out["mse"][i] = float(np.mean((p - t) ** 2))
    return out

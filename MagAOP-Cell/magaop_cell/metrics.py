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
    true_std = np.sqrt(ctrl_var[None, :] * np.exp(np.clip(true_logvar, -6.0, 6.0)))
    pred_std = np.sqrt(ctrl_var[None, :] * np.exp(np.clip(pred_logvar, -2.0, 2.0)))
    return float(np.mean((pred_mean - true_mean) ** 2 + (pred_std - true_std) ** 2))

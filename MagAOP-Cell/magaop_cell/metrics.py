"""Evaluation metrics and cryptographic split utilities for MagAOP-Cell."""
from __future__ import annotations

import hashlib
import numpy as np


def make_sealed_split(
    target_ids: np.ndarray,
    seed: int = 0,
    test_frac: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic SHA-256 hash-sorted sealed test split + (inner, outer, tr) partition.

    The sealed test set (`test`) is identical across all seeds; `seed` only shuffles
    the non-test development pool into `inner` (1/8), `outer` (1/8), and `tr` (6/8).
    """
    ids = np.asarray(target_ids)
    order = np.argsort(ids)
    n_test = max(1, int(len(ids) * test_frac))
    test = order[:n_test]
    rest = order[n_test:]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(rest)
    m = max(2, len(perm) // 8)
    inner, outer, tr = perm[:m], perm[m : 2 * m], perm[2 * m :]
    return tr, inner, outer, test


def hash_target_names(names: list[str], salt: str = "rsi-k562-v1") -> np.ndarray:
    """Create SHA-256 cryptographic keys for perturbation target names."""
    return np.array(
        [hashlib.sha256(f"{salt}|{n}".encode("utf-8")).hexdigest() for n in names]
    )


def per_target_metrics(
    pred: np.ndarray,
    y: np.ndarray,
    cis: np.ndarray | None = None,
    topk_jaccard: int = 50,
) -> np.ndarray:
    """Compute per-target cis-masked [dPCC, MAE, SignAcc, MSE, TopK_Jaccard].

    Returns an array of shape (N, 5). Safely handles empty or single-gene rows.
    """
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    N, G = y.shape
    if N == 0 or G == 0:
        return np.zeros((N, 5), dtype=np.float64)

    valid = np.ones((N, G), dtype=bool)
    if cis is not None:
        cis = np.asarray(cis)
        mask = (cis >= 0) & (cis < G)
        valid[np.flatnonzero(mask), cis[mask]] = False

    n = np.maximum(valid.sum(axis=1), 1)
    a = (pred - (pred * valid).sum(axis=1, keepdims=True) / n[:, None]) * valid
    b = (y - (y * valid).sum(axis=1, keepdims=True) / n[:, None]) * valid
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    pcc = np.divide((a * b).sum(axis=1), denom, out=np.zeros(N), where=denom > 1e-12)

    diff = pred - y
    mae = (np.abs(diff) * valid).sum(axis=1) / n
    mse = ((diff ** 2) * valid).sum(axis=1) / n
    nonzero = (y != 0) & valid
    sign = ((np.sign(pred) == np.sign(y)) & nonzero).sum(axis=1) / np.maximum(1, nonzero.sum(axis=1))

    k = min(topk_jaccard, max(1, G - 1))
    jacc = np.zeros(N, dtype=np.float64)
    for i in range(N):
        v = valid[i]
        idx_v = np.flatnonzero(v)
        if len(idx_v) == 0:
            continue
        kk = min(k, len(idx_v))
        top_p = set(idx_v[np.argpartition(-np.abs(pred[i, idx_v]), kk - 1)[:kk]].tolist())
        top_y = set(idx_v[np.argpartition(-np.abs(y[i, idx_v]), kk - 1)[:kk]].tolist())
        union = len(top_p | top_y)
        jacc[i] = len(top_p & top_y) / union if union > 0 else 0.0

    return np.stack([pcc, mae, sign, mse, jacc], axis=1)


def compute_pds(
    pred: np.ndarray,
    y: np.ndarray,
    cis: np.ndarray | None = None,
) -> np.ndarray:
    """VCC 2026 Perturbation Discrimination Score (cis-masked pairwise L1 distance rank)."""
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    N, G = y.shape
    if N < 2:
        return np.full(N, 0.5, dtype=np.float64)

    pds = np.zeros(N, dtype=np.float64)
    for i in range(N):
        valid = np.ones(G, dtype=bool)
        if cis is not None and 0 <= cis[i] < G:
            valid[cis[i]] = False
        dists = np.abs(y[:, valid] - pred[i, valid][None, :]).mean(axis=1)
        own = dists[i]
        others = np.delete(dists, i)
        pds[i] = (others > own).mean() + 0.5 * (others == own).mean()
    return pds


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

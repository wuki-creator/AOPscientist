"""Unit tests for external validation baselines, CV splits, Systema-style metrics, and FM fields."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from magaop_cell.baselines import additive_combo_baseline, mean_baseline, ridge_loo
from magaop_cell.metrics import compute_w2_sq, extended_metrics, hash_target_names, make_cv_split

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ridge_loo_recovers_linear_map():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 12))
    W = rng.normal(size=(12, 20))
    y = X @ W + 0.5
    tr = np.arange(60)
    pred, lam = ridge_loo(X, y, tr)
    assert pred.shape == y.shape and lam <= 0.1
    assert np.max(np.abs(pred[60:] - y[60:])) < 1e-2


def test_mean_and_additive_combo_baseline():
    rng = np.random.default_rng(3)
    names = np.array(["A", "B", "C", "A_B", "A_D", "E_F"])
    y = rng.normal(size=(len(names), 16))
    tr = np.array([0, 1, 2])
    mb = mean_baseline(y, tr)
    assert np.allclose(mb[3], y[tr].mean(axis=0))

    fallback = np.zeros_like(y)
    pred, seen = additive_combo_baseline(names, y, tr, fallback, sep="_")
    assert seen.tolist() == [-1, -1, -1, 2, 1, 0]
    assert np.allclose(pred[3], y[0] + y[1])
    assert np.allclose(pred[4], 0.0)


def test_extended_metrics_and_symmetric_w2():
    rng = np.random.default_rng(7)
    y = rng.normal(size=(25, 40))
    ref = rng.normal(size=40)
    cis = np.arange(25)

    perf = extended_metrics(y, y, ref, cis=cis)
    assert np.allclose(perf["pearson_delta"], 1.0, atol=1e-6)
    assert np.allclose(perf["pearson_delta_de"], 1.0, atol=1e-6)
    assert np.allclose(perf["direction_de"], 1.0, atol=1e-6)
    assert np.allclose(perf["centered_pearson"], 1.0, atol=1e-6)
    assert np.allclose(perf["mse"], 0.0, atol=1e-10)

    const_pred = np.repeat(ref[None, :], len(y), axis=0)
    m_const = extended_metrics(const_pred, y, ref, cis=cis)
    assert np.allclose(m_const["centered_pearson"], 0.0, atol=1e-8)

    lv_extreme = rng.uniform(-5.0, 5.0, size=(10, 40))
    w2 = compute_w2_sq(y[:10], y[:10], lv_extreme, lv_extreme, np.ones(40))
    assert abs(w2) < 1e-12


def test_make_cv_split_partition_and_disjointness():
    ids = hash_target_names([f"G{i}" for i in range(97)])
    seen_test: list[int] = []
    for fold in range(5):
        tr, inner, outer, test = make_cv_split(ids, fold=fold, n_folds=5)
        sets = [set(tr.tolist()), set(inner.tolist()), set(outer.tolist()), set(test.tolist())]
        assert sum(len(s) for s in sets) == len(ids)
        assert len(set().union(*sets)) == len(ids)
        seen_test.extend(test.tolist())
    assert sorted(seen_test) == list(range(len(ids)))


def test_make_fm_field_averaging(tmp_path: Path):
    genes = np.array(["G1", "G2", "G3"])
    emb = np.array([[1.0, 0.0], [0.0, 3.0], [2.0, 2.0]], dtype=np.float32)
    np.savez_compressed(tmp_path / "ge.npz", genes=genes, emb=emb)
    np.savez_compressed(tmp_path / "tg.npz", names=np.array(["G1", "G1_G2", "G1_MISSING"]))
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "make_fm_field.py"),
            "--gene-emb", str(tmp_path / "ge.npz"),
            "--targets", str(tmp_path / "tg.npz"),
            "--sep", "_",
            "--out", str(tmp_path / "out.npz"),
        ],
        check=True,
    )
    out = np.load(tmp_path / "out.npz", allow_pickle=True)
    assert out["names"].tolist() == ["G1", "G1_G2"]
    assert np.allclose(out["embedding"][0], [1.0, 0.0])
    assert np.allclose(out["embedding"][1], [0.5, 1.5])

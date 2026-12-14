"""Numerical controls and holdout invariants. No torch or network required."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_control import control_stack as cs, interval, metrics, ontology, partitions
from baselines import ridge_loo


class TestControlStack(unittest.TestCase):
    def test_reference_ridge_penalty_matches_refitting(self):
        rng = np.random.default_rng(123)
        penalties = (0.01, 0.1, 1., 10., 100.)
        for _ in range(20):
            x = rng.normal(size=(9, 5)) + 4
            y = rng.normal(size=(9, 3)) - 3
            k = x[:8] @ x[:8].T
            path = cs.press_path(k, k, y[:8], penalties)
            errors = [np.square(y[:8] - loo).mean() for _, loo, _ in path]
            _, selected = ridge_loo(x, y, np.arange(8), penalties)
            self.assertEqual(selected, penalties[np.argmin(errors)])

    def test_press_including_intercept_matches_refitting(self):
        rng = np.random.default_rng(34)
        x = rng.normal(size=(15, 6)) + 10
        y = rng.normal(size=(12, 7)) + 6
        k = x @ x[:12].T
        for penalty, deleted, query in cs.press_path(k[:12], k[12:], y):
            for i in range(len(x)):
                fit = np.arange(len(y)) != i
                mean = x[:12][fit].mean(0)
                train = x[:12][fit] - mean
                weight = np.linalg.solve(train.T @ train + penalty * np.eye(6), train.T @ y[fit])
                expected = (x[i] - mean) @ weight + y[fit].mean(0)
                np.testing.assert_allclose(np.vstack((deleted, query))[i], expected, atol=1e-9)

    def test_split_integrity(self):
        ids = metrics.hash_target_names([str(i) for i in range(38)])
        tests = []
        for tr, te in partitions(ids):
            self.assertFalse(set(tr) & set(te))
            tests.extend(te)
        self.assertEqual(sorted(tests), list(range(len(ids))))
        with self.assertRaises(ValueError):
            list(partitions(["a"] * 10))

    def test_fit_does_not_depend_on_other_queries(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(20, 5))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = rng.normal(size=(16, 6))
        k = {"within": x @ x.T}
        tr, cis = np.arange(16), np.arange(16) % 6
        p, _ = cs.fit_stack(k, tr, [16], y, cis)
        q, _ = cs.fit_stack(k, tr, [17, 16, 19], y, cis)
        for name in p:
            np.testing.assert_allclose(p[name][0], q[name][1], atol=1e-10)
        with self.assertRaises(ValueError):
            cs.fit_stack(k, tr, [15], y, cis)
        with self.assertRaises(ValueError):
            cs.fit_stack(k, tr, [16], y, cis + 1)

    def test_constant_responses_and_singular_kernel(self):
        k = {"within": np.ones((12, 12))}
        preds, _ = cs.fit_stack(k, np.arange(10), [10, 11], np.full((10, 5), 2), np.full(10, -1))
        for p in preds.values():
            np.testing.assert_allclose(p, 2, atol=1e-8)

    def test_annotations_missingness_and_component_partition(self):
        ids = metrics.hash_target_names(list("ABCDEFGHIJ"))
        with TemporaryDirectory() as folder:
            for name in ontology.LIBRARIES:
                (Path(folder) / (name + ".gmt")).write_text(
                    "a (GO:1)\t\tA\tB\nb (GO:2)\t\tB\tC\n", encoding="utf8")
            k, info = ontology.gene_kernel(ids, folder)
        self.assertEqual(info["matched"], 3)
        np.testing.assert_allclose(k[3:, 3:], np.eye(7))
        self.assertAlmostEqual(k[0, 1], 2 ** -0.5)
        folds, groups = ontology.component_folds(ids, k)
        self.assertEqual(groups[0], groups[2])
        for tr, te in folds:
            self.assertLess(k[np.ix_(tr, te)].max(), 0.5)
            self.assertFalse(set(groups[tr]) & set(groups[te]))

    def test_bootstrap_resamples_whole_groups(self):
        diff = np.array([[1.], [2.], [3.], [6.]])
        ci = interval(diff, groups=np.array([0, 0, 0, 1]), repeats=1000)
        np.testing.assert_allclose(ci, [[2., 6.]])

    def test_heldout_controls_cannot_change_panel_or_training(self):
        import h5py
        from prepare_control import build
        rng = np.random.default_rng(2026)
        symbols = [f"G{i}" for i in range(15)]
        names = np.array(["control"] * 20 + symbols * 3, dtype="S")
        batch = np.repeat([1, 2], len(names))
        with h5py.File("in_memory", "w", driver="core", backing_store=False) as f:
            f["obs/perturbation"] = np.tile(names, 2)
            f["var/gene_name"] = np.array(symbols, dtype="S")
            f["obs/batch"] = batch
            f.create_dataset("X", data=rng.poisson(4, (len(batch), len(symbols))), chunks=(12, 5))
            before, _ = build(f, 1, 8, 2)
            f["X"][len(names):len(names) + 20, :] = np.arange(1, 16)[None]
            after, _ = build(f, 1, 8, 2)
        for key in ("y", "within", "adjusted", "readouts", "cis", "ids"):
            np.testing.assert_array_equal(before[key], after[key])
        self.assertFalse(np.allclose(before["truth"], after["truth"]))


if __name__ == "__main__":
    unittest.main()

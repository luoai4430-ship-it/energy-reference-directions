"""Small deterministic controls that require neither a dataset nor PyTorch."""

import csv
from pathlib import Path
import unittest

import numpy as np
from energyref.targets import SEEDS, axis_design, residual_protocol, subset, target

ROOT = Path(__file__).resolve().parents[1]


class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(393)
        x = np.repeat(rng.dirichlet(np.ones(6), size=50), 2, axis=0)
        y = x @ rng.normal(size=6) + rng.normal(size=100) * 0.15
        cls.data = dict(
            c=x, y=y, train=np.arange(80), test=np.arange(80, 100), offset=x @ rng.normal(size=6)
        )

    def test_orthogonality_and_inverse(self):
        d = self.data
        x, y, t, i = [d[k] for k in ("c", "y", "train", "test")]
        for db in ("jarvis", "mp"):
            fit = axis_design(x, y, t, db)
            beta, axes = fit
            u = x[t] @ beta - y[t].mean()
            for j in range(17, 49):
                b = axes[f"a{j}"]
                self.assertAlmostEqual(float(u @ (x[t] @ b)), 0.0, places=10)
                for sign in "pm":
                    z = target(d, db, f"a{j}{sign}", fit)
                    self.assertAlmostEqual(z.sd, y[t].std(), places=10)
                    self.assertAlmostEqual(z.mean, y[t].mean(), places=10)
                    physical = z.labels[t].astype(float) * z.sd + z.mean
                    np.testing.assert_allclose(
                        physical[::2] - physical[1::2], y[t][::2] - y[t][1::2], atol=1.0e-6
                    )
                    np.testing.assert_allclose(
                        z.restore((y[i] - z.correction - z.mean) / z.sd), y[i], atol=1.0e-12
                    )
                    np.testing.assert_allclose(z.correction[::2], z.correction[1::2], atol=1.0e-12)
            for j in subset(db):
                v = x[t] @ axes[f"n{j}"]
                self.assertAlmostEqual(np.linalg.norm(v), np.linalg.norm(u))
                self.assertAlmostEqual(v.mean(), 0.0)
                self.assertGreater(abs(v @ u), 1.0e-8)
            baseline = target(d, db, "proj", fit)
            shifted = target(d, db, "proj-physical", fit)
            np.testing.assert_array_equal(baseline.labels[t], shifted.labels[t])
            np.testing.assert_allclose(baseline.correction, shifted.correction, atol=1.0e-10)
            with self.assertRaises(ValueError):
                target(d, db, "n00p", fit)

    def test_row_space(self):
        X = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]], float)
        test = np.array([[0.5, 0.5, 0], [0, 0, 1], [1, 0, 0]])
        y = np.array([0.5, 1.0, 0.2, 1.3])
        delta = np.array([2.0, 1.0, 4.0])
        a = residual_protocol(X, y, test)
        b = residual_protocol(X, y + X @ delta, test)
        np.testing.assert_array_equal(a[-1], [True, False, True])
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_allclose(b[3] - a[3] - test @ delta, [0.0, -4.0, 0.0], atol=1.0e-10)

    def test_selection(self):
        self.assertEqual(subset("jarvis"), [19, 23, 28, 31, 36, 37, 38, 42])
        self.assertEqual(subset("mp"), [20, 22, 27, 31, 33, 45, 46, 48])

    def test_run_coverage(self):
        for db in ("jarvis", "mp"):
            with (ROOT / f"results/compact/{db}_trials.csv").open() as f:
                rows = list(csv.DictReader(f))
            models = ["original", "cgcnn", "schnet"] if db == "jarvis" else ["original"]
            expected = set()
            for model in models:
                for s in SEEDS:
                    expected.update((model, k, 24, s) for k in ("base", "mirror", "proj"))
                    expected.update(
                        (model, f"a{j}{sign}", 24, s) for j in range(17, 49) for sign in "pm"
                    )
                    if model == "original":
                        expected.update((model, k, 96, s) for k in ("base", "mirror"))
                        for prefix, n in [("n", 24), ("a", 96)]:
                            expected.update(
                                (model, f"{prefix}{j}{sign}", n, s)
                                for j in subset(db)
                                for sign in "pm"
                            )
            actual = {(r["model"], r["target"], int(r["epochs"]), int(r["seed"])) for r in rows}
            self.assertEqual(len(rows), len(actual))
            self.assertSetEqual(expected, actual)


if __name__ == "__main__":
    unittest.main()

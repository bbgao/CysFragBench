"""Small deterministic tests. Execute with %run test_revision.py in Spyder."""

import unittest
import sys
from pathlib import Path
from itertools import combinations
from types import SimpleNamespace
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import revision_metrics as m
import revision_data as d
import run_revision as run


def example():
    rows = []
    for s, n, extra, h in [
        ("s0", 25, 3, 1),
        ("s1", 25, 2, 0),
        ("s2", 23, 2, 2),
        ("s3", 25, 0, None),
        ("no_history", 35, 0, 3),
    ]:
        for j in range(n + extra):
            rows.append(("A", "X", s, s, "c%02d" % j, int(j == h), j < n))
    t = pd.DataFrame(
        rows,
        columns=[
            "study_id",
            "condition_id",
            "site_id",
            "protein",
            "compound_id",
            "y",
            "strict",
        ],
    )
    prior = pd.Series([1, 2, 3, 6], index=["s0", "s1", "s2", "s3"])
    p = {
        "D": np.ones(len(t)),
        "DWE": t.y.to_numpy() + 2 * (~t.strict.to_numpy()).astype(float),
    }
    return t, prior, p


class TestRevision(unittest.TestCase):
    def test_ties(self):
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
        u = np.array([0, 0, 1, 1, 1, 0, 0, 0])
        expected = np.mean(
            [
                (y[list(q)].sum() > 0, y[list(q)].sum(), u[list(q)].sum())
                for q in combinations(range(len(y)), 5)
            ],
            axis=0,
        )
        np.testing.assert_allclose(m.top(y, np.ones(len(y)), u), expected)

    def test_eligibility_and_reversal(self):
        t, prior, x = example()
        (a, r), (b, _), (e, _) = [
            m.panel(t, prior, x, 0, z) for z in ["I", "II", "III"]
        ]
        self.assertEqual([len(a), len(b), len(e)], [3, 3, 4])
        self.assertEqual([a.n.sum(), b.n.sum(), e.n.sum()], [75, 80, 105])
        self.assertEqual([a.hits.sum(), b.hits.sum(), e.hits.sum()], [2, 2, 3])
        self.assertEqual(r.support.tolist(), [1])
        self.assertEqual(r.D.tolist(), [0.5])
        self.assertEqual(r.DWE.tolist(), [1.0])
        self.assertAlmostEqual(a.D_success.mean(), 2 / 15)
        self.assertGreater(b.DWE_unknown.sum(), 0)
        self.assertAlmostEqual(a.DWE_unknown.sum(), 0)
        z = m.displacement(a, b, 50)
        self.assertGreater(
            z.loc[z.contrast.eq("DWE_minus_D"), "panel_II_minus_I_pp"].iloc[0], 0
        )
        self.assertEqual(a.loc[a.site_id.eq("s3"), "hits"].item(), 0)

    def test_permutation(self):
        p = d.permutation(101, 1701)
        np.testing.assert_array_equal(np.sort(p), np.arange(101))
        self.assertTrue((p != np.arange(101)).all())
        np.testing.assert_array_equal(p, d.permutation(101, 1701))

    def test_scaffold_boundaries(self):
        t = pd.DataFrame(
            {
                "scaffold": pd.Categorical(np.repeat(np.arange(36), 4)),
                "strict": np.tile([True, True, False, False], 36),
            }
        )
        t.loc[:3, "strict"] = False
        folds = [d.partition(t, 5, q, q == 314) for q in [314, 101, 202, 303]]
        for v in folds:
            self.assertEqual(len(set(v)), 5)
            self.assertTrue((v.reshape(-1, 4) == v[::4, None]).all())
        self.assertFalse(np.array_equal(folds[0], folds[1]))

    def test_archive_integrity(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            a = SimpleNamespace(archive=p, reuse=True)
            f = p / "fold0_physchem16__fragment.npy"
            np.save(f, np.array([0.2, 0.9]))
            run.save_json(
                f.with_suffix(".json"),
                dict(arm="physchem16__fragment", fold="0", sha256=run.digest(f)),
            )
            np.testing.assert_array_equal(run.archive_score(a, 0, "D", 2), [0.2, 0.9])
            np.save(f, np.array([0.3, 0.9]))
            with self.assertRaises(ValueError):
                run.archive_score(a, 0, "D", 2)

    def test_paired_bootstrap(self):
        x = pd.DataFrame(
            {
                "protein": ["a", "a", "b"],
                "D_success": [0.1, 0.3, 0.5],
                "DWE_success": [0.2, 0.4, 0.6],
            }
        )
        draws = m.bootstrap(x, ["D", "DWE"], 100)
        np.testing.assert_allclose(draws[:, 1] - draws[:, 0], 0.1)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRevision)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise RuntimeError("Test failure")

import sys, tempfile, itertools, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from types import SimpleNamespace
import numpy as np, pandas as pd
from scipy import sparse
from audit import paired, success

from experiments import rank_rows, fit, derange, evaluate, holdout, cluster_mapping
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


def example():
    n = 16 * 30
    d = pd.DataFrame(
        dict(
            site_row=np.repeat(np.arange(16), 30),
            chem_row=np.tile(np.arange(30), 16),
            study_id="test",
            condition_id="one",
            cell_line="a",
            assay_system="lysate",
            concentration_uM=25,
            incubation_min=60,
        )
    )
    d["site_id"] = "s" + d.site_row.astype(str)
    d["protein"] = d.site_id
    d["y"] = ((d.site_row + d.chem_row) % 5 == 0).astype(np.uint8)
    return d


class Tests(unittest.TestCase):
    def test_eligible(self):
        t = example()
        train = t.copy()
        train.loc[train.site_row == 1, "y"] = 0
        test = t[(t.site_row != 2) | (t.chem_row < 24)].copy()
        test.loc[test.site_row == 3, "y"] = 0
        q = holdout(train, test)
        self.assertEqual(q.site_row.nunique(), 14)
        self.assertIn(3, q.site_row.unique())
        r, n = rank_rows(train, 314)
        self.assertEqual(n.tolist(), [30] * 15)
        self.assertTrue(
            all(
                len(set(x)) == 1
                for x in np.split(r.site_row.to_numpy(), np.cumsum(n)[:-1])
            )
        )
        perm = derange(SimpleNamespace(sites=list(range(16))), train, 1)
        self.assertEqual(perm[1], 1)
        self.assertEqual((perm == np.arange(16)).sum(), 1)

    def test_butina(self):
        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048, includeChirality=True
        )
        fps = [
            gen.GetFingerprint(Chem.MolFromSmiles(s))
            for s in ["CC", "CC", "CO", "CCN", "CCC", "c1ccccc1", "OC=O", "C#N"]
        ]
        c, f, v = cluster_mapping(fps, [1] * 8)
        self.assertEqual(f[0], f[1])
        self.assertEqual(len(set(f)), 5)
        self.assertLessEqual(max(v), 1)

    def test_model_smoke(self):
        tr = example()
        rng = np.random.default_rng(8)
        b = {
            k: sparse.csr_matrix(rng.random((16, 4), dtype=np.float32))
            for k in ["window", "esm", "af", "alt", "se", "sw"]
        }
        b["warhead"] = sparse.csr_matrix(np.eye(30, dtype=np.float32))
        store = SimpleNamespace(sites=list(range(16)), blocks=b)
        frag = sparse.csr_matrix(rng.random((30, 6), dtype=np.float32))
        for method, arm in [
            ("rank", "DWEA"),
            ("binary", "CAT"),
            ("linear", "FW"),
            ("tuned", "D"),
            ("binary", "ALT"),
            ("binary", "SHUFFLE"),
        ]:
            scores = fit(store, frag, tr, tr, arm, method, 314, 1, 3)
            self.assertEqual(len(evaluate({arm: scores}, tr)), 16)

    def test_grid(self):
        from experiments import combine_grid, designs

        old = pd.read_csv(Path(__file__).parent / "repeats.csv")
        counts = (
            old.query('prior=="all" and study=="ALL"').groupby("run")["groups"].first()
        )
        new = pd.DataFrame(
            [
                dict(run=r, model_seed=s, study="ALL", groups=counts[r], delta_pp=0.0)
                for r, s, _, _ in designs("grid")
            ]
        )
        grid = combine_grid(new)
        self.assertEqual(len(grid), 12)
        self.assertEqual(grid.groupby("split_seed").size().tolist(), [3] * 4)
        self.assertEqual(grid.groupby("model_seed").size().tolist(), [4] * 3)


if __name__ == "__main__":
    unittest.main()

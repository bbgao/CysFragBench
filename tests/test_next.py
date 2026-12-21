"""Small deterministic regression tests. No local datasets or network required."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tempfile import TemporaryDirectory

import biggs as b
import numpy as np
import pandas as pd
import preference as p


class Checks(unittest.TestCase):
    def test_reversal_and_stereo(self):
        # A wins at two sites and B at another. Site four is a double negative.
        rows = []
        for i in range(4):
            for j in range(25):
                rows.append(
                    dict(
                        site_id=f"P{i}:1",
                        study_id="S",
                        condition_id="C",
                        protein=f"P{i}",
                        compound_id=f"m{j:02}",
                        connectivity="conn",
                        y=int((i < 2 and j == 0) or (i == 2 and j == 1)),
                    )
                )
        x = pd.DataFrame(rows)
        aliases = pd.DataFrame(
            dict(
                study_id=["S", "S"],
                compound_id=["m00", "m01"],
                pair_group_id=["A", "A"],
            )
        )
        prior = pd.Series([1, 1, 2, 1], index=x.site_id.unique())
        rv, st, counts = p.get_pairs(x, prior, aliases, "0")
        self.assertEqual((len(rv), len(st), counts.matched_rows.sum()), (3, 3, 4))
        self.assertTrue(x.y.iloc[st.win.to_numpy()].eq(1).all())
        self.assertTrue(x.y.iloc[st.loss.to_numpy()].eq(0).all())
        for q in [rv, st]:
            q["scaf_lo"] = q["scaf_hi"] = "benzene"
            q["physchem16__fragment"] = q.direction
            q["ecfp4_achiral__window"] = 0.5
            q["ecfp4__window"] = 1
        arms = ["physchem16__fragment", "ecfp4_achiral__window", "ecfp4__window"]
        res, _ = p.calculate(rv, arms, "reversal", 10, 7)
        np.testing.assert_allclose(res.accuracy, [0.5, 0.5, 1])
        res, _ = p.calculate(st, arms, "stereo", 10, 7)
        np.testing.assert_allclose(res.accuracy, [2 / 3, 0.5, 1])
        self.assertEqual(res.ties.iloc[1], 3)
        prior[:] = 0
        rv, st, _ = p.get_pairs(x, prior, aliases, "0")
        self.assertTrue(rv.empty)
        self.assertEqual(len(st), 3)

    def test_equal_pair_weights_and_paired_draws(self):
        t = pd.DataFrame(
            dict(
                lo=["a", "a", "a", "c"],
                hi=["b", "b", "b", "d"],
                scaf_lo=list("xxxy"),
                scaf_hi=list("xxxy"),
                protein=list("psqp"),
                site_id=list("psqp"),
                candidate=[1.0, 1.0, 1.0, 0.0],
            )
        )
        t["ecfp4_achiral__window"] = 0.5
        t["same"] = t.candidate
        res, _ = p.calculate(
            t, ["candidate", "ecfp4_achiral__window", "same"], "stereo", 50, 314
        )
        self.assertEqual(res.row_accuracy.iat[0], 0.75)
        self.assertEqual(res.accuracy.iat[0], 0.5)
        self.assertEqual(res.crossed_high.iat[0], res.crossed_high.iat[2])
        self.assertEqual(res.delta_crossed_low.iat[1], 0)
        self.assertGreater(res.crossed_high.iat[0], 0.5)

    def test_chemistry(self):
        ids = ["a", "b", "c", "d"]
        x = pd.DataFrame(
            dict(
                compound_id=ids,
                study_id=["S"] * 4,
                pair_group_id=["P", "P", "Q", "Q"],
                pair_mapping_status=["verified_reciprocal"] * 4,
                connectivity_id=["X"] * 4,
                canonical_isomeric_smiles=[
                    "C[C@H](F)Cl",
                    "C[C@@H](F)Cl",
                    "CC(F)Cl",
                    "C[C@@H](F)Cl",
                ],
            )
        )
        with TemporaryDirectory() as tmp:
            x.to_csv(Path(tmp) / "compound_aliases.csv", index=False)
            valid, audit = p.stereo_registry(Path(tmp), x)
            self.assertEqual(set(valid.compound_id), {"a", "b"})
            self.assertIn("unspecified_stereo", set(audit.reason))

    def test_ties_and_negative_groups(self):
        x = pd.DataFrame(
            dict(
                site_id=["p:1"] * 25 + ["q:1"] * 25,
                protein=["p"] * 25 + ["q"] * 25,
                cell_line=["A"] * 50,
                prior=[1] * 50,
                y_strict=[1] + [0] * 49,
            )
        )
        for k in b.ARMS:
            x[k] = 0.2
        r = b.rankings(x, "y_strict")
        self.assertEqual(len(r), 2)
        self.assertAlmostEqual(r.random_s5.mean(), 0.1)
        self.assertAlmostEqual(r[b.PRIMARY + "_s5"].mean(), 0.1)
        self.assertAlmostEqual(r[b.PRIMARY + "_p5"].mean(), 0.02)
        self.assertEqual(r[b.PRIMARY + "_ap"].count(), 1)
        self.assertTrue(all(row["delta_pp"] == 0 for row in b.paired(r, {}, 20, 7)))

    def test_partial_data_block(self):
        with TemporaryDirectory() as name:
            path = Path(name)
            b.c.save(path / "extraction_manifest.json", {"allow_partial": True})
            with self.assertRaisesRegex(ValueError, "Partial extraction"):
                b.candidates(b.SimpleNamespace(data=path), {}, None, None, path)


if __name__ == "__main__":
    unittest.main(argv=["test_next.py"], verbosity=2, exit=False)

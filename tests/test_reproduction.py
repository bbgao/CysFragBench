"""Checks for reconstruction, scaffold isolation and label handling."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from cys_core import rank, top, windows_matrix
from cyslens.extract_cyslens import parser, run
from pipeline import import_cyslens
from reference import partitions


class ReconstructionChecks(unittest.TestCase):
    def test_fold_membership_independent_of_labels(self):
        data = pd.DataFrame(
            {
                "compound_id": list("aabbcddefg"),
                "scaffold": pd.Categorical(list("xxxxzyypqr")),
                "y": [1, 0] * 5,
            }
        )
        folds, mapping, counts = partitions(data, 3, 314)
        np.testing.assert_array_equal(
            folds, partitions(data.assign(y=1 - data.y), 3, 314)[0]
        )
        self.assertTrue(counts.shared_scaffold.eq(0).all())
        self.assertEqual(len(data), counts.test.sum())
        self.assertEqual(5, counts.test_hits.sum())
        self.assertTrue(mapping.compound_id.is_unique)
        self.assertEqual(
            mapping.groupby("scaffold", observed=True).fold.nunique().max(), 1
        )

    def test_expected_hits_and_success_are_distinct(self):
        _, ends, h = rank(np.array([1, 1, 0, 0]), np.zeros(4))
        hits, success = top(ends, h, 2)
        self.assertAlmostEqual(hits, 1)
        self.assertAlmostEqual(success, 5 / 6)

    def test_window(self):
        m = windows_matrix(["MKTAYIAKQRCQISFVKSHFS"])
        self.assertEqual(m.shape, (1, 462))
        np.testing.assert_array_equal(m.toarray().reshape(21, 22).sum(1), np.ones(21))

    def test_cyslens_to_condition_table(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ids = ["P1_A2", "P1_A2_ent"]
            pd.DataFrame(
                {
                    "Well_rnm_ent": ids,
                    "Well_rnm": ["P1_A2", "P1_A3"],
                    "Smiles": ["C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O"],
                    "paired_library_id": ids[::-1],
                }
            ).to_csv(root / "registry.csv", index=False)
            pd.DataFrame(
                {
                    "Uniprot": ["P12345", "Q12345"],
                    "Cysteine": [2, 1],
                    "Uniprot_sequence": ["ACDE", "CAG"],
                    "Motif": ["ACD", "XCA"],
                    "P1_A2_ratio": [4, 2],
                    "P1_A2_ent_ratio": [1.2, None],
                }
            ).to_csv(root / "matrix.csv", index=False)
            run(
                parser().parse_args(
                    [
                        "--table2",
                        str(root / "registry.csv"),
                        "--table3",
                        str(root / "matrix.csv"),
                        "--out",
                        str(root / "extracted"),
                        "--chem-features",
                    ]
                )
            )
            import_cyslens(root / "extracted", root / "converted")
            obs = pd.read_csv(root / "converted/observations.csv.gz")
            self.assertEqual(len(obs), 3)
            self.assertEqual(obs.strict_label.isna().sum(), 1)
            self.assertEqual(obs.strict_label.sum(), 1)
            self.assertEqual(obs.condition_id.nunique(), 1)
            self.assertTrue(
                pd.read_csv(root / "converted/fragments.csv")
                .pair_mapping_status.eq("verified_reciprocal")
                .all()
            )

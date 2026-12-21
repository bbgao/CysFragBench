import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from af_features import COLUMNS, describe_file, extract, load_block


def write_fragment(path):
    # Numbering starts at 41, deliberately different from FASTA coordinates.
    lines = []
    for residue, name in enumerate(("ALA", "CYS", "GLY"), 41):
        x = (residue - 41) * 3.8
        atoms = {
            "N": (x, 0, 0),
            "CA": (x + 1.45, 0.2, 0),
            "C": (x + 2.40, 1.2, 0.2),
            "O": (x + 2.30, 2.4, 0.2),
        }
        if name != "GLY":
            atoms["CB"] = (x + 1.8, -0.7, 1.2)
        if name == "CYS":
            atoms["SG"] = (x + 1.5, -2.4, 1.5)
        for atom, (ax, ay, az) in atoms.items():
            lines.append(
                f"ATOM  {len(lines) + 1:5d} {atom:4} {name} A{residue:4d}    "
                f"{ax:8.3f}{ay:8.3f}{az:8.3f}{1:6.2f}{84:6.2f}          {atom[0]:>2}\n"
            )
    with gzip.open(path, "wt") as fh:
        fh.writelines(lines)
        fh.write("END\n")


class AlphaFoldMapping(unittest.TestCase):
    def test_fragment_mapping_and_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "AF-P1-F2-model_v6.pdb.gz"
            write_fragment(p)
            found, _ = describe_file(p, "MMACGV", [4])
            margin, confidence, values, number = found[4]
            row = dict(zip(COLUMNS, values, strict=True))
            self.assertEqual((margin, confidence, number), (1, 84, 42))
            self.assertEqual(row["residues_7p5A"], 2)
            self.assertEqual(row["fraction_A_7p5A"], 0.5)
            self.assertGreater(row["sg_sasa_A2"], 0)
            self.assertEqual(sum(row[s] for s in ["helix", "strand", "coil"]), 1)
            self.assertEqual(describe_file(p, "ACGACG", [2])[0], {})

    def test_cache_alignment_and_unmapped_isoform(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_fragment(root / "AF-P1-F1-model_v6.pdb.gz")
            ref = root / "ref.fa"
            ref.write_text(">P1\nACG\n>P1-2\nACG\n")
            sites = root / "sites.csv"
            pd.DataFrame(
                [
                    ("P1:2", "P1", "2"),
                    ("P1-2:2", "P1-2", "2.0"),
                    ("P1:2", "P1", "2"),  # Duplicate usable registry row.
                    ("Gygi2021:invalid:control:18", "P1", ""),
                    ("P1:0", "P1", "0"),
                    ("P1:bad", "P1", "malformed"),
                    ("P1:2", "P1", "2.5"),
                    ("P1:inf", "P1", "inf"),
                    ("wrong:2", "P1", "2"),
                    (":2", "", "2"),
                ],
                columns=["site_id", "accession", "position_1based"],
            ).to_csv(sites, index=False)
            extract(sites, ref, root, 6, root / "cache")
            rejected = pd.read_csv(root / "cache/rejected_site_rows.csv.gz")
            self.assertEqual(rejected.input_row.tolist(), list(range(4, 11)))
            self.assertEqual(
                rejected.reason.value_counts().to_dict(),
                {"invalid_position": 5, "site_key_mismatch": 1, "missing_accession": 1},
            )
            path = root / "cache/site_af.npz"
            x, conf, _ = load_block(path, ["P1-2:2", "P1:2"], ref)
            np.testing.assert_array_equal(x[:, 0], [0, 1])
            self.assertTrue(np.isnan(conf[0]))
            self.assertEqual(conf[1], 84)
            with self.assertRaises(ValueError):
                load_block(path, ["unknown:2"], ref)
            ref.write_text(">P1\nACC\n")
            with self.assertRaises(ValueError):
                load_block(path, ["P1:2"], ref)

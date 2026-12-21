"""Run: python -m unittest -v test_pipeline.py"""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from pipeline import (
    OBS,
    Writer,
    chemistry,
    extract,
    make_sites,
    merge,
    parse_ratios,
)


class ScientificChecks(unittest.TestCase):
    def test_missing_not_negative(self):
        v, s = parse_ratios(pd.Series(["NA", "", 0, -1, "inf", "bad", 1, 4]))
        self.assertEqual(
            s.tolist(),
            [
                "missing",
                "missing",
                "nonpositive",
                "nonpositive",
                "nonfinite",
                "not_numeric",
                "valid",
                "valid",
            ],
        )
        self.assertTrue(v.iloc[:6].isna().all())

    def test_stereo_preserved(self):
        f = pd.DataFrame(
            {
                "source_fragment_id": ["a", "b", "c"],
                "study_id": "test",
                "smiles_original": [
                    "N[C@H](C)C(=O)O",
                    "N[C@@H](C)C(=O)O",
                    "C[C@@H](N)C(=O)O",
                ],
            }
        )
        f, b = chemistry(f)
        self.assertNotEqual(f.compound_id[0], f.compound_id[1])
        self.assertEqual(f.compound_id[0], f.compound_id[2])
        self.assertEqual(f.connectivity_id.nunique(), 1)
        self.assertEqual(b.shape, (3, 2048))

    def test_positions_and_isoforms(self):
        d = pd.DataFrame(
            {
                "Uniprot ID": ["sp|P12345-2|X", "P12345", "P12345"],
                "Site Position": [2, 2.5, 0],
                "Gene Symbol": "G",
                "Peptide Sequence": "K.AC.R",
                "Gene + Site": "G_C2",
            }
        )
        s = make_sites(d, "s", "c", 2, 2021)
        self.assertEqual(s.site_id[0], "P12345-2:2")
        self.assertEqual(s.position_0based[0], 1)
        self.assertEqual(s.site_eligible.tolist(), [True, False, False])

    def test_merge_conditions_duplicates_and_censoring(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            inputs = []
            for study, system in [("one", "live_cell"), ("two", "lysate")]:
                p = root / study
                p.mkdir()
                inputs.append(p)
                pd.DataFrame(
                    [
                        dict(
                            study_id=study,
                            source_fragment_id="A",
                            compound_id="m",
                            connectivity_id="g",
                        )
                    ]
                ).to_csv(p / "fragments.csv", index=False)
                pd.DataFrame(
                    [
                        dict(
                            site_id="P:1",
                            accession="P",
                            position_1based=1,
                            position_0based=0,
                        )
                    ]
                ).to_csv(p / "sites.csv.gz", index=False)
                (p / "run_report.json").write_text(json.dumps({"status": "completed"}))
                rows = []
                for i, site in enumerate(["P:1", "P:2", "P:2", "P:3"]):
                    r = dict.fromkeys(OBS, "")
                    r.update(
                        observation_id=study + str(i),
                        study_id=study,
                        condition_id=study,
                        site_id=site,
                        source_fragment_id="A",
                        compound_id="m",
                        competition_ratio=4,
                        log2_cr=2,
                        measurement_status="valid",
                        site_eligible=True,
                        structure_valid=True,
                        ml_eligible=True,
                        strict_label=1,
                        assay_system=system,
                        cap_flag="at_or_above_documented_cap" if i == 3 else "uncapped",
                    )
                    rows.append(r)
                w = Writer(p / "observations.csv.gz", OBS)
                w.write(pd.DataFrame(rows))
                w.close()
            merge(inputs, root / "out")
            out = root / "out"
            x = pd.read_csv(out / "ml_condition_training.csv.gz")
            self.assertEqual(len(x), 4)  # duplicates removed, contexts retained
            self.assertEqual(x[x.site_id == "P:1"].condition_id.nunique(), 2)
            self.assertEqual(len(pd.read_csv(out / "observations.csv.gz")), 8)

    def test_cv_join_and_reported_ratio(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            lib = root / "library.xlsx"
            mat = root / "matrix.xlsx"
            pd.DataFrame({"Compound ": ["CL1"], "SMILES": ["CC(=O)CCl"]}).to_excel(
                lib, index=False
            )
            with pd.ExcelWriter(mat) as w:
                pd.DataFrame(
                    {
                        "Uniprot ID": ["sp|P12345|X"],
                        "Site Position": [2],
                        "Gene Symbol": ["G"],
                        "Peptide Sequence": ["K.AC.R"],
                        "Gene + Site": ["G_C2"],
                        "CL1": [20],
                    }
                ).to_excel(w, sheet_name="screen", index=False)
                pd.DataFrame(
                    {"Gene + Site": ["OTHER_C2", "G_C2"], "CL1": [0.7, 0.1]}
                ).to_excel(w, sheet_name="Screen Bio. Rep CV", index=False)
            cfg = {
                "2021": {
                    "table5": str(lib),
                    "table6": str(mat),
                    "table7": str(mat),
                    "table8": str(mat),
                }
            }
            extract(2021, cfg, root / "out")
            x = pd.read_csv(root / "out/observations.csv.gz")
            self.assertEqual(len(x), 3)
            self.assertTrue(x.reported_cv.eq(0.1).all())
            self.assertTrue(x.competition_ratio.eq(20).all())
            self.assertTrue(x.cap_flag.eq("at_or_above_documented_cap").all())
            self.assertEqual(x.condition_id.nunique(), 3)


if __name__ == "__main__":
    unittest.main()

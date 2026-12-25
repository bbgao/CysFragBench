"""Small tests for the audit. No screen files or model fitting required."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
import cr2_audit as audit


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.b = pd.DataFrame(dict(
            study_id=list("AAABBB"), valid=[True]*5+[False],
            raw_ratio=[1.2, 1.9999, 2.0, 3.9999, 4., 3.],
            strict=[True, False, True, True, True, True],
            y=[0, 0, 1, 1, 1, 1]))

    def test_boundaries(self):
        t = audit.verify([audit.summarize(self.b.iloc[:2]),audit.summarize(self.b.iloc[2:])],
                         self.path, (2,1))
        self.assertEqual((t.cr2_rows, t.cr2_hits, t.added_2_to_lt4, t.excluded), (4,3,2,1))

    def test_old_labels(self):
        self.b.loc[[2,3],["strict","y"]] = [False,0]
        with self.assertRaisesRegex(ValueError,"labels disagree"):
            audit.verify([audit.summarize(self.b)], self.path, (2,1))

    def test_empty_interval(self):
        self.b.loc[[2,3],"valid"] = False
        with self.assertRaisesRegex(ValueError,"No validated"):
            audit.verify([audit.summarize(self.b)], self.path, (2,1))


if __name__ == "__main__":
    unittest.main()

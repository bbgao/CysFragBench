"""Run the offline test suite."""

import sys
import unittest
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / d) for d in ("scripts", "prepare")]
if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(here))
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())

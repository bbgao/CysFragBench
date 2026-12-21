"""Check reference inputs or compare all 14 rebuilt tables with the paper."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"


def verify_inputs():
    record = json.loads((RESULTS / "Analysis_record.json").read_text())
    expected = record["external"]["extraction"]["files"]
    files = {
        Path("inputs/biggs") / ("PRIDE" if name.endswith(".csv") else "") / name: h
        for name, h in expected.items()
    }
    files[Path("inputs/human.fasta")] = next(
        h
        for n, h in record["fragment_benchmark"]["input_sha256"].items()
        if n.endswith(".fasta")
    )
    bad = []
    for path, expected in files.items():
        result = "missing"
        if path.is_file():
            with path.open("rb") as stream:
                result = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected != result:
            bad.append(f"{path}  expected {expected}  observed {result}")
        else:
            print("Matched", path)
    return bad


def compare(folder):
    bad = []
    for i in range(1, 15):
        name = f"Additional file {i}.csv"
        try:
            original = pd.read_csv(RESULTS / "Additional_files" / name)
            rebuilt = pd.read_csv(folder / name)
            pd.testing.assert_frame_equal(
                original,
                rebuilt,
                check_dtype=False,
                check_exact=False,
                rtol=1e-8,
                atol=1e-10,
            )
            print("Matched", name, len(original), "rows")
        except (AssertionError, ValueError, OSError) as exc:
            bad.append(f"{name}  {str(exc)[:400]}")
    return bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        action="store_true",
        help="Check the five original reference and external input hashes",
    )
    parser.add_argument("--tables", type=Path, default=Path("work/rebuilt_tables"))
    args = parser.parse_args()
    errors = verify_inputs() if args.inputs else compare(args.tables)
    if errors:
        raise SystemExit("\n".join(errors))

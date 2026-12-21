"""Verify the 80 Biggs Table 1 transcriptions against the analysis map."""

import hashlib

import pandas as pd

EXPECTED = "0ced28742d1ee0ed660c95378669df30f04fce94a08ce402837928b38825394a"


def verify_map(x):
    if len(x) != 80 or not x.compound_number.is_unique:
        raise ValueError("Expected exactly 80 distinct PP identifiers")
    lines = sorted(
        row.compound_number + "\t" + row.smiles + "\n" for row in x.itertuples()
    )
    if hashlib.sha256("".join(lines).encode()).hexdigest() != EXPECTED:
        raise ValueError(
            "PP identifiers or SMILES differ from the manuscript map. Check spaces, line breaks and stereochemistry."
        )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from rdkit import Chem

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument(
        "--out", type=Path, default=Path("work/biggs_measured_v2/biggs_compounds.csv")
    )
    a = p.parse_args()
    x = pd.read_csv(a.table, dtype=str, keep_default_na=False)[
        ["compound_number", "smiles"]
    ]
    x.compound_number = x.compound_number.str.strip()
    x.smiles = x.smiles.str.replace(r"\s+", "", regex=True)
    verify_map(x)
    x["stereo_unspecified"] = [
        sum(
            str(i.specified) == "Unspecified"
            for i in Chem.FindPotentialStereo(Chem.MolFromSmiles(s))
        )
        for s in x.smiles
    ]
    x.to_csv(a.out, index=False, mode="x")
    print("All 80 PP identifiers and SMILES match the archived analysis.")

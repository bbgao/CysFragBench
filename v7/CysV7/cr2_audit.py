"""Independent, per-study counts from numerical ratios after sequence validation."""

import numpy as np
import pandas as pd


def summarize(chunk):
    v = chunk.loc[chunk.valid]
    r = v.raw_ratio.to_numpy(dtype=np.float64)
    low = r <= 1.2
    added = (r >= 2.0) & (r < 4.0)
    old = r >= 4.0
    return (
        pd.DataFrame(
            dict(
                study=v.study_id.to_numpy(),
                validated=np.ones(len(v), dtype=np.int64),
                low=low,
                excluded=(r > 1.2) & (r < 2.0),
                added_2_to_lt4=added,
                cr4_hits=old,
                cr4_rows=low | old,
                cr2_hits=added | old,
                cr2_rows=low | added | old,
                actual_hits=v.y.to_numpy(dtype=np.int64),
                actual_rows=v.strict.to_numpy(dtype=bool),
                mismatches=(v.y.to_numpy() != (old | added))
                | (v.strict.to_numpy() != (old | added | low)),
            )
        )
        .groupby("study")
        .sum()
    )


def verify(tables, out, original=(28613318, 21457)):
    report = pd.concat(tables).groupby(level=0).sum().astype("int64")
    report.loc["ALL"] = report.sum()
    report.to_csv(out / "threshold_audit.csv")
    print(report.to_string(), flush=True)
    t = report.loc["ALL"]
    if (t.cr4_rows, t.cr4_hits) != original:
        raise ValueError(
            "CR4 reference counts changed. Check input files and validation."
        )
    if t.added_2_to_lt4 <= 0:
        raise ValueError(
            "No validated measurements in [2,4). Inspect the upstream ratio table."
        )
    if (
        t.mismatches
        or t.actual_hits != t.cr4_hits + t.added_2_to_lt4
        or t.actual_rows != t.cr4_rows + t.added_2_to_lt4
        or t.actual_rows + t.excluded != t.validated
    ):
        raise ValueError(
            "CR2 labels disagree with raw measurements. See threshold_audit.csv."
        )
    print("CR2 audit passed. Additional positives", int(t.added_2_to_lt4), flush=True)
    return t

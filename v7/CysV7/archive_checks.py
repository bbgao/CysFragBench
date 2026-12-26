"""Read only the v6 supplement. No source screens or fitted models required."""

from pathlib import Path
import argparse
import zipfile
import pandas as pd
import numpy as np


def summarize(source, out):
    with zipfile.ZipFile(source) as z:

        def table(n):
            return pd.read_csv(
                z.open("Tables/Additional_files/Additional file " + str(n) + ".csv")
            )

        b = table(17)
        ext = table(11)
        ov = table(37)
        v = table(19)
        paired = table(20)
        cl = pd.read_csv(z.open("CysFragBench/results/v5/butina_membership.csv"))
    c = b.success5_physchem16__fragment
    s = b.success5_physchem16__window_esm
    if not c.isin([0, 1]).all() or not s.isin([0, 1]).all():
        raise ValueError("Fractional pair. Review ties.")
    counts = pd.DataFrame(
        [
            dict(
                both=int((c * s).sum()),
                neither=int(((1 - c) * (1 - s)).sum()),
                control_only=int((c * (1 - s)).sum()),
                sequence_only=int((s * (1 - c)).sum()),
                eligible_hit_groups=len(b),
                development_matches=int(ov.exact_in_1226.sum()),
                external_compounds=len(ov),
            )
        ]
    )
    clusters = pd.DataFrame(
        [
            dict(
                cutoff=0.60,
                at_or_above=int(cl.max_train_similarity.ge(0.60).sum()),
                compounds=len(cl),
                fraction=cl.max_train_similarity.ge(0.60).mean(),
            )
        ]
    )
    x = (
        ext.query("panel=='frozen'")
        .pivot(
            index=["endpoint", "groups", "hit_groups", "hit_proteins"],
            columns="arm",
            values="successful_groups",
        )
        .reset_index()
    )
    base = (
        v.query("prior=='all' and arm in ['random','D','DWE']")
        .pivot(
            index=["panel", "study", "groups", "hit_groups"],
            columns="arm",
            values="success_pct",
        )
        .reset_index()
    )
    t = paired.query("prior=='all' and baseline=='D' and candidate=='DWE'")[
        ["study", "panel", "delta_pp", "low_pp", "high_pp", "net_successes"]
    ]
    base = base.merge(t, on=["study", "panel"], validate="1:1")
    base["share_of_net_pct"] = (
        100
        * base.net_successes
        / base.panel.map(base[base.study == "ALL"].set_index("panel").net_successes)
    )
    if not np.allclose(base.DWE - base.D, base.delta_pp):
        raise ValueError("Unexpected aggregate differences")
    if not (len(b) == 7 and len(ov) == 80 and len(cl) == 1226 and len(base) == 12):
        raise ValueError("Unexpected archive. Use version 6.")
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [
        ("panels_v6", base),
        ("biggs_strict_pairs", counts),
        ("biggs_recovery", x),
        ("butina_overlap", clusters),
    ]:
        data.to_csv(out / (name + ".csv"), index=False)
        print(name)
        print(data.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", type=Path, required=True)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "archive_summary"
    )
    a = p.parse_args()
    summarize(a.zip, a.out)

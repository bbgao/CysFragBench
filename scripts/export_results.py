"""Reconstruct the 14 manuscript tables from the completed run directories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from external_audit import audit, summarize


def export(work, out):
    out.mkdir(parents=True, exist_ok=False)

    def put(x, k):
        x.to_csv(out / f"Additional file {k}.csv", index=False, float_format="%.10g")

    def inp(z, f):
        return pd.read_csv(z / (f + ".csv"))

    s, m, p, b, w = [
        work / x
        for x in [
            "site_specificity_v1",
            "molfeat_window_v1",
            "preference_v1",
            "biggs_known_v1",
            "known_site_all_models_v1",
        ]
    ]
    cfg = json.loads((s / "manifest.json").read_bytes())
    sha = lambda z: hashlib.sha256((z / "manifest.json").read_bytes()).hexdigest()
    assert cfg["previous_sha256"] == sha(m)
    assert (
        sha(s)
        == json.loads((p / "settings.json").read_bytes())["step1"]
        == json.loads((b / "validation.json").read_bytes())["plan"]["step1"]
    )
    co = inp(s, "cohort_counts")
    h = (
        inp(s, "metrics")
        .query("arm=='physchem16__fragment' and study!='ALL'")
        .groupby("study")[["n", "hits"]]
        .sum()
    )
    assert (
        co.set_index("study_id").retained - h.n
    ).abs().sum() == 0 and h.hits.sum() == 21457
    print(co.join(h, on="study_id"))
    ab = inp(s, "paired_changes")
    sm = inp(m, "primary")
    met = (
        inp(m, "metrics")
        .query('study=="ALL"')
        .groupby("arm")
        .agg(global_AP=("AP", "mean"), global_AUROC=("AUROC", "mean"))
    )
    sm = sm.join(met, on="arm").merge(
        inp(m, "features")[["arm", "fragment_columns"]], how="left", on="arm"
    )
    crit = "cohort=='ge1' and study=='ALL' and panel=='fixed25' and K==5 and metric=='fraction_ge1'"
    sm = sm.join(
        inp(m, "paired_changes")
        .query(crit + " and baseline=='ecfp4'")
        .set_index("candidate")[["delta", "ci_low", "ci_high"]]
        .add_suffix("_vs_ecfp4"),
        on="arm",
    )
    put(sm, 2)
    tab = inp(s, "metrics")
    put(tab, 3)
    subset = ab.query(
        "cohort in ['ge1','exact1','two_to_four','ge5'] and panel=='fixed25' and K==5 and metric=='fraction_ge1'"
    ).copy()
    put(subset, 7)
    put(inp(s, "primary_by_fold"), 4)
    put(inp(p, "reversal_summary"), 9)
    put(inp(p, "stereo_summary"), 10)
    ext, ranks = summarize(*audit(b))
    ext = ext.map(lambda v: float(f"{v:.9g}") if isinstance(v, float) else v)
    for row in inp(b, "primary").query("cell_line=='ALL'").itertuples():
        x = ext[
            (ext.panel == "frozen")
            & (ext.endpoint == "y_strict")
            & (ext.arm == ("random_expectation" if row.arm == "random" else row.arm))
        ].iloc[0]
        assert np.isclose(row.groups * row.success, x.successful_groups) and np.isclose(
            row.precision * 5 * row.groups, x.top5_hits
        )
    put(ext, 11)
    put(ranks, 13)
    put(inp(b, "paired_success5").query('subset=="known_pair_disjoint"'), 12)
    put(inp(s, "topK").query("cohort=='ge1' and panel=='fixed25'"), 6)
    t = inp(s, "AP").query("cohort=='ge1' and study=='ALL'").set_index("arm")
    r = (
        inp(s, "topK")
        .query("cohort=='ge1' and study=='ALL' and panel=='fixed25' and K==5")
        .set_index("arm")
    )
    r = r[
        [
            "groups",
            "sites",
            "proteins",
            "groups_with_hits",
            "fraction_ge1",
            "precision",
            "mean_hits",
            "EF",
        ]
    ].copy()
    r["mixed_group_AP"] = t["mean_AP"]
    r["mean_global_AP"] = tab.query("study=='ALL'").groupby("arm").AP.mean()
    r["balanced_accuracy"] = (
        inp(s, "reversals").query('study=="ALL"').set_index("arm").balanced_accuracy
    )
    r["success_given_hit_available"] = r.fraction_ge1 * r.groups / r.groups_with_hits
    put(r.reset_index(), 5)
    u = (
        inp(w, "topK")
        .query("cohort=='ge1' and panel=='fixed25' and K==5 and study=='ALL'")
        .copy()
    )
    # The fragment-only AP was not included in the archived ECFP4 supplementary table.
    global_ap = (
        inp(work / "reference", "metrics")
        .query('study=="ALL" and method=="lightgbm" and arm!="chem_context"')
        .groupby("arm")
        .AP.mean()
    )
    u["global_AP"] = u.arm.map(global_ap.round(6))
    put(u, 8)
    from cys_core import WARHEADS as war

    put(
        pd.DataFrame(
            [(k, v) for k, v in war.items()]
            + [("unassigned", "No match to any preceding pattern")],
            columns=["flag", "SMARTS_or_rule"],
        ),
        1,
    )
    put(inp(b, "availability"), 14)
    print("Saved 14 tables in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("work/rebuilt_tables"))
    args = parser.parse_args()
    export(args.work, args.out)

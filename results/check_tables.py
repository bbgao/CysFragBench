"""Verify aggregate totals and planned contrasts. Run with Python 3 and pandas."""

import json
import math
from pathlib import Path

import pandas as pd

base = Path(__file__).resolve().parent


def table(i):
    return pd.read_csv(base / "Additional_files" / f"Additional file {i}.csv")


def close(x, y):
    if not math.isclose(float(x), float(y), rel_tol=1e-7, abs_tol=1e-8):
        raise ValueError(f"Disagreement between {x} and {y}")


def require(test):
    if not test:
        raise ValueError("Check input files and denominators")


record = json.loads((base / "Analysis_record.json").read_text())
plan = record["external"]["plan"]
require(plan["step1"] == record["pair_challenges"]["step1"])
require(
    plan["alignment"]
    == record["pair_challenges"]["alignment"]
    == record["site_benchmark"]["alignment"]
)
require(plan["inputs"] == record["site_benchmark"]["input_sha256"])
require(plan["esm"] == record["site_benchmark"]["esm_sha256"])
require(
    all(
        r["matched_ids"] and r["shared_scaffolds"] == 0
        for r in record["site_benchmark"]["window_sources"]
    )
)
ctrl, model = "physchem16__fragment", plan["primary"]
require(model == "physchem16__window_esm")
require(plan["metric"] == "Success@5" and plan["minimum_candidates"] == 25)
require(len(table(1)) == 13)
require(len(table(2).query('arm!="random"')) == 10)
m = table(3).query("study=='ALL'")
main = table(5).set_index("arm")
for key, rows in m.groupby("arm"):
    require(len(rows) == rows.fold.nunique() == 5)
    require(rows.n.sum() == 28613318 and rows.hits.sum() == 21457)
    close(rows.AP.mean(), main.loc[key, "mean_global_AP"])
    row = main.loc[key]
    close(row.precision * 5, row.mean_hits)
    close(
        row.fraction_ge1 * row.groups / row.groups_with_hits,
        row.success_given_hit_available,
    )
    check = table(6).query('study=="ALL" & K==5 & arm==@key')
    close(check.fraction_ge1.item(), row.fraction_ge1)
    close(
        table(9).query("study=='ALL' & arm==@key").accuracy.item(),
        row.balanced_accuracy,
    )
require(main.groups.eq(47032).all() and main.groups_with_hits.eq(4708).all())
d = main.loc[model, "fraction_ge1"] - main.loc[ctrl, "fraction_ge1"]
for item in [
    table(4).query("study=='ALL' & baseline==@ctrl & candidate==@model"),
    table(7).query(
        "cohort=='ge1' & study!='ALL' & baseline==@ctrl & candidate==@model"
    ),
]:
    require(item.groups.sum() == 47032)
    close(
        (item.groups * item.candidate_success).sum() / 47032
        if "candidate_success" in item
        else (item.groups * item.candidate_value).sum() / 47032,
        main.loc[model, "fraction_ge1"],
    )
    deltas = item.delta_pp / 100 if "delta_pp" in item else item.delta
    close((deltas * item.groups).sum() / 47032, d)
print(f"Additional successful groups per 1,000 = {1000 * d:.3f}")
print(
    f"Share of net gain from Singh = {item.loc[item.study == 'CysLENS_2026', 'groups'].item() * item.loc[item.study == 'CysLENS_2026', 'delta'].item() / (47032 * d):.2%}"
)
close(
    table(8).query("arm=='full'").fraction_ge1.item(),
    table(2).query("arm=='ecfp4'").fraction_ge1.item(),
)
for i in (9, 10):
    pairs = table(i)
    require((pairs.wins + pairs.losses + pairs.ties == pairs.rows).all())
    require(
        (
            ((pairs.wins + 0.5 * pairs.ties) / pairs.rows - pairs.row_accuracy).abs()
            < 1e-8
        ).all()
    )
r = table(11).query("endpoint=='y_strict'")
f = r.query("panel=='frozen'").set_index("arm")
require(
    f.loc[model, "successful_groups"] == 4 and f.loc[ctrl, "successful_groups"] == 5
)
require(f.groups.eq(1917).all() and f.hit_groups.eq(7).all())
chg = table(12).query(
    "cell_line=='ALL' & endpoint=='y_strict' & baseline==@ctrl & candidate==@model"
)
close(chg.delta_pp.item(), f.loc[model, "success_pct"] - f.loc[ctrl, "success_pct"])
ranks = table(13)
for key in plan["arms"]:
    row = r.query("panel=='measured_eligibility' & arm==@key").iloc[0]
    close(ranks[key].le(5).sum(), row.successful_groups)
    close(ranks.hits.sum(), row.positives)
    close(ranks.loc[ranks.eligible, "hits"].sum(), f.loc[key, "positives"])
av = table(14).query("cell_line=='ALL' & endpoint=='y_strict'").set_index("subset")
require(
    av.loc["known_pair_disjoint", "eligible25"] == 1917
    and av.loc["new_scaffold", "eligible25"] == 0
)
print("All aggregate checks passed.")

"""Post hoc diagnostic of frozen Biggs scores. Uses pandas and numpy only."""

import json
from math import comb

import numpy as np
import pandas as pd


def top5(y, scores):
    # Uniform ordering inside the tie that includes rank five.
    cut = np.sort(scores)[-5]
    higher = scores > cut
    tied = scores == cut
    above = int(y[higher].sum())
    take = 5 - int(higher.sum())
    size, hits = int(tied.sum()), int(y[tied].sum())
    success = 1.0 if above else 1.0 - comb(size - hits, take) / comb(size, take)
    return success, above + hits * take / size


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(run):
    doc = json.loads((run / "validation.json").read_text(encoding="utf-8"))
    plan = doc["plan"]
    arms = plan["arms"]
    check(
        (plan["panel"], plan["metric"], plan["minimum_candidates"], plan["endpoint"])
        == ("known_pair_disjoint", "Success@5", 25, "y_strict"),
        "Unexpected plan",
    )
    d = pd.read_csv(
        run / "external_scores.csv.gz",
        **(
            {"float_precision": "round_trip"}
            if int(pd.__version__.split(".")[0]) < 3
            else {}
        ),
    )
    check(len(d) == doc["scored_rows"], "Row count differs from validation.json")
    keys = ["cell_line", "site_id"]
    check(not d.duplicated(keys + ["compound_id"]).any(), "Duplicate observation")
    check(
        d.prior.ge(1).all() and np.isfinite(d[arms]).all().all(),
        "Check prior and scores",
    )
    flag = d.seen_pair.astype(str).str.lower()
    check(flag.isin(["true", "false", "1", "0"]).all(), "Unexpected seen_pair")
    d = d.loc[flag.isin(["false", "0"])].copy()
    all_groups, details = [], []
    for label in ["y_strict", "y_paper_threshold"]:
        check(d[label].dropna().isin([0, 1]).all(), "Invalid label")
        groups = []
        for (cell, site), raw in d.groupby(keys):
            g = raw[raw[label].notna()]
            if g.empty:
                continue
            rec = dict(
                endpoint=label,
                cell_line=cell,
                site_id=site,
                protein=g.protein.iat[0],
                measured=len(raw),
                labeled=len(g),
                hits=int(g[label].sum()),
                eligible=len(g) >= 25,
            )
            groups.append(rec)
            if not rec["hits"]:
                continue
            for arm in arms:
                for pool, frame in [("labeled", g), ("measured", raw)]:
                    # For the larger pool, count only recovered confirmed positives.
                    # Other rows may be unlabeled. No activity is imputed for them.
                    hit = frame[label].eq(1).to_numpy(dtype=bool)
                    score = frame[arm].to_numpy(dtype=float)
                    good = score[hit].max()
                    s, h = top5(hit, score) if len(frame) >= 5 else (np.nan, np.nan)
                    details.append(
                        dict(
                            **rec,
                            arm=arm,
                            pool=pool,
                            first_hit_rank_best=int((score > good).sum() + 1),
                            first_hit_rank_worst=int(
                                (score >= good).sum()
                                - ((score == good) & hit).sum()
                                + 1
                            ),
                            success5=s,
                            hits_in_five=h,
                        )
                    )
        all_groups.extend(groups)

    return pd.DataFrame(all_groups), pd.DataFrame(details)


KEYS = ["cell_line", "site_id"]


def summarize(groups, detail):
    assert (groups.eligible == groups.labeled.ge(25)).all()
    assert not groups.duplicated(["endpoint"] + KEYS).any()
    rows = []
    for endpoint, gg in groups.groupby("endpoint"):
        for panel, pool, sel in [
            ("frozen", "labeled", gg.eligible),
            ("expanded_ranking", "measured", gg.eligible),
            ("measured_eligibility", "measured", gg.measured.ge(25)),
        ]:
            g = gg[sel]
            pos = g[g.hits.gt(0)]
            d = detail[(detail.endpoint == endpoint) & (detail.pool == pool)].merge(
                pos, how="inner", on=list(groups.columns), validate="many_to_one"
            )
            assert not d.duplicated(KEYS + ["arm"]).any() and len(d) == 6 * len(pos)
            n = len(g)
            rand_s = sum(
                1 - comb(m - h, 5) / comb(m, 5) for m, h in zip(pos[pool], pos.hits)
            )
            rand_h = (5 * pos.hits / pos[pool]).sum()
            info = dict(
                endpoint=endpoint,
                panel=panel,
                groups=n,
                candidates=g[pool].sum(),
                sites=g.site_id.nunique(),
                hit_groups=len(pos),
                hit_proteins=pos.protein.nunique(),
                positives=pos.hits.sum(),
            )

            def store(arm, s, h):
                rows.append(
                    dict(
                        **info,
                        arm=arm,
                        successful_groups=s,
                        top5_hits=h,
                        success_pct=100 * s / n,
                        observed_hit_recovery_pct=100 * h / pos.hits.sum(),
                        observed_hits_per_100_picks=100 * h / (5 * n),
                        hit_enrichment=h / rand_h,
                    )
                )

            store("random_expectation", rand_s, rand_h)
            for arm, a in d.groupby("arm"):
                s, h = a.success5.sum(), a.hits_in_five.sum()
                store(arm, s, h)
    rank = detail[(detail.pool == "measured") & (detail.endpoint == "y_strict")].copy()
    assert rank.first_hit_rank_best.eq(rank.first_hit_rank_worst).all()
    ranks = rank.pivot(
        index=["site_id", "cell_line", "eligible", "measured", "labeled", "hits"],
        columns="arm",
        values="first_hit_rank_best",
    )
    return pd.DataFrame(rows), ranks.reset_index()

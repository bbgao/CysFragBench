"""Group-equal outcomes. Never supply an ambiguous CR as a negative training label."""

from math import comb

import numpy as np
import pandas as pd
from revision_core import KEY, check
from revision_data import TARGET


def top(y, s, unknown):
    # Return expected success, hit count and ambiguous slots for exactly five picks.
    threshold = np.partition(s, -5)[-5]
    better = s > threshold
    tied = s == threshold
    n = int(tied.sum())
    slots = 5 - int(better.sum())
    h = int(y[tied].sum())
    b = int(y[better].sum())
    success = 1.0 if b else 1.0 - comb(n - h, slots) / comb(n, slots)
    return (
        success,
        b + slots * h / n,
        unknown[better].sum() + slots * unknown[tied].sum() / n,
    )


def reversal(d, score, fold):
    # Call only with labeled prior-supported groups of size >=25.
    a = d.reset_index(drop=True)[KEY + ["compound_id", "y"]].copy()
    a["i"] = np.arange(len(a))
    v = a[a.y == 1].merge(a[a.y == 0], on=KEY, suffixes=("_p", "_n"))
    keys = ["study_id", "condition_id", "lo", "hi"]
    if v.empty:
        return pd.DataFrame(
            columns=["study_id", "condition_id", "lo", "hi", "fold", "support", *score]
        )
    p = v.compound_id_p.to_numpy()
    n = v.compound_id_n.to_numpy()
    f = p < n
    v["lo"] = np.where(f, p, n)
    v["hi"] = np.where(f, n, p)
    v["dir"] = f.astype(int)
    for arm, x in score.items():
        diff = x[v.i_p.to_numpy()] - x[v.i_n.to_numpy()]
        v[arm] = (diff > 0).astype(float) + 0.5 * (diff == 0)
    g = v.groupby(keys + ["dir"], observed=True, sort=False)
    u = g[list(score)].mean()
    u["n"] = g.size()
    u = u.reset_index()
    k = u.groupby(keys, observed=True, sort=False)
    z = k[list(score)].mean()
    z["support"] = k.n.min().where(k.size().eq(2))
    z = z.dropna(subset=["support"]).reset_index()
    z["fold"] = fold
    check((z.D == 0.5).all(), "The fixed-order control must score exactly 0.5")
    return z


def panel(te, prior, score, f, which):
    # I strict pool. II same groups, measured pool. III measured eligibility and pool.
    mask = te.site_id.isin(prior.index).to_numpy()
    if which == "I":
        mask = mask & te.strict.to_numpy()
    sub = te.loc[mask, KEY + ["protein", "compound_id", "strict", "y"]].copy()
    g = sub.groupby(KEY, observed=True, sort=False)
    keep = (
        g.strict.transform("sum").ge(25)
        if which == "II"
        else g.y.transform("size").ge(25)
    )
    ix = np.flatnonzero(mask)[keep.to_numpy()]
    sub = sub.loc[keep].reset_index(drop=True)
    x = {k: v[ix] for k, v in score.items()}
    check(all(np.isfinite(v).all() for v in x.values()), "Missing candidate scores")
    g = sub.groupby(KEY, observed=True, sort=False)
    t = g.agg(
        n=("y", "size"),
        hits=("y", "sum"),
        labeled=("strict", "sum"),
        protein=("protein", "first"),
    ).reset_index()
    t["prior"] = t.site_id.astype(object).map(prior).astype(int)
    t["fold"] = f
    data = np.zeros((len(t), len(x) + 1, 3))
    unknown = ~sub.strict.to_numpy()
    y = sub.y.to_numpy()
    order = np.argsort(g.ngroup().to_numpy(), kind="stable")
    ends = np.r_[0, np.cumsum(t.n.to_numpy())]
    if len(t):
        check(
            np.array_equal(np.add.reduceat(y[order], ends[:-1]), t.hits.to_numpy()),
            "Group alignment",
        )
    for i, (n, h, m) in enumerate(zip(t.n, t.hits, t.labeled)):
        if h == 0 and m == n:
            continue
        pos = order[ends[i] : ends[i + 1]]
        for j, v in enumerate(x.values()):
            data[i, j] = top(y[pos], v[pos], unknown[pos])
        data[i, -1] = [1 - comb(n - h, 5) / comb(n, 5), 5 * h / n, 5 * (n - m) / n]
    for j, k in enumerate([*x, "random"]):
        for q, metric in enumerate(["success", "hits5", "unknown"]):
            t[k + "_" + metric] = data[:, j, q]
    rv = reversal(sub, x, f) if which == "I" else None
    return t, rv


def verify(t, r, f):
    goal = TARGET.loc[f]
    check(
        len(t) == goal.groups and len(r) == goal.reversal_contexts,
        "Original group/pair count mismatch",
    )
    for arm, suffix in [("D", "fragment"), ("DW", "window"), ("DWE", "window_esm")]:
        if arm + "_success" not in t:
            continue
        if arm != "DW":
            target = goal.baseline_success if arm == "D" else goal.candidate_success
            check(
                abs(t[arm + "_success"].mean() - target) < 1e-7,
                f"Fold {f} {arm} Success@5 changed",
            )
        check(
            abs(r[arm].mean() - goal["reversal_physchem16__" + suffix]) < 1e-7,
            f"Original fold {f} {arm} reversal accuracy changed",
        )


def bootstrap(t, arms, reps):
    # All comparisons share each resampled set of parent proteins.
    code, levels = pd.factorize(t.protein)
    m = len(levels)
    if m < 2:
        return None
    sums = np.zeros((m, len(arms)))
    np.add.at(sums, code, t[[u + "_success" for u in arms]].to_numpy())
    n = np.bincount(code)
    rng = np.random.default_rng(314)
    pieces = []
    for i in range(0, reps, 64):
        ids = rng.integers(m, size=(min(64, reps - i), m))
        w = np.stack([np.bincount(z, minlength=m) for z in ids]).astype(float)
        pieces.append((w @ sums) / (w @ n)[:, None])
    return np.vstack(pieces)


def summarize(panels, rv, arms, reps):
    rows, contrasts, folds, reversals = [], [], [], []
    names = [*arms, "random"]
    pairs = [("D", u) for u in arms if u != "D"] + [("random", "D"), ("random", "DWE")]
    if "DW" in arms:
        pairs.append(("DW", "DWE"))
    for u in arms:
        if u == "ID" or u.startswith("shuffle"):
            pairs.append((u, "DWE"))
            if "DW" in arms:
                pairs.append((u, "DW"))
    for label, t in panels.items():
        for study, g in [("ALL", t), *t.groupby("study_id", observed=True)]:
            if not len(g):
                continue
            for f, b in g.groupby("fold"):
                for u in names:
                    folds.append(
                        dict(
                            panel=label,
                            study=study,
                            fold=f,
                            arm=u,
                            groups=len(b),
                            hits=b.hits.sum(),
                            candidates=b.n.sum(),
                            success_pct=100 * b[u + "_success"].mean(),
                        )
                    )
            for cohort, b in [
                ("all", g),
                ("one", g[g.prior == 1]),
                ("two_to_four", g[g.prior.between(2, 4)]),
                ("five_plus", g[g.prior >= 5]),
            ]:
                if not len(b):
                    continue
                meta = dict(
                    panel=label,
                    study=study,
                    prior=cohort,
                    groups=len(b),
                    sites=b.site_id.nunique(),
                    proteins=b.protein.nunique(),
                    candidates=b.n.sum(),
                    intermediate=(b.n - b.labeled).sum(),
                    hits=b.hits.sum(),
                    hit_groups=b.hits.gt(0).sum(),
                )
                draws = bootstrap(b, names, reps)
                for u in names:
                    hits = b[u + "_hits5"].sum()
                    random = b.random_hits5.sum()
                    rows.append(
                        dict(
                            **meta,
                            arm=u,
                            success_pct=100 * b[u + "_success"].mean(),
                            successes=b[u + "_success"].sum(),
                            recovered_hits=hits,
                            observed_precision_pct=100 * hits / (5 * len(b)),
                            ambiguous_picks=b[u + "_unknown"].sum(),
                            hit_enrichment=hits / random if random else np.nan,
                        )
                    )
                for base, cand in pairs:
                    diff = b[cand + "_success"] - b[base + "_success"]
                    ci = (
                        [np.nan, np.nan]
                        if draws is None
                        else np.quantile(
                            100
                            * (
                                draws[:, names.index(cand)]
                                - draws[:, names.index(base)]
                            ),
                            [0.025, 0.975],
                        )
                    )
                    contrasts.append(
                        dict(
                            **meta,
                            baseline=base,
                            candidate=cand,
                            delta_pp=100 * diff.mean(),
                            low_pp=ci[0],
                            high_pp=ci[1],
                            net_successes=diff.sum(),
                            gain_per_1000=1000 * diff.mean(),
                        )
                    )
    for study, g in [("ALL", rv), *rv.groupby("study_id", observed=True)]:
        for support in [1, 3]:
            z = g[g.support >= support]
            for u in arms:
                reversals.append(
                    dict(
                        study=study,
                        min_each_direction=support,
                        pair_contexts=len(z),
                        arm=u,
                        balanced_accuracy_pct=100 * z[u].mean() if len(z) else np.nan,
                    )
                )
    return dict(
        top5=pd.DataFrame(rows),
        paired=pd.DataFrame(contrasts),
        fold_results=pd.DataFrame(folds),
        reversals=pd.DataFrame(reversals),
    )


def displacement(original, expanded, reps):
    """Same test groups. How much does admitting intermediates change each gain?"""
    keys = KEY + ["fold"]
    cols = ["D_success", "DWE_success", "hits", "labeled"]
    j = original[keys + cols + ["protein"]].merge(
        expanded[keys + cols],
        on=keys,
        how="inner",
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    check(
        len(j) == len(original) == len(expanded)
        and j.hits_a.eq(j.hits_b).all()
        and j.labeled_a.eq(j.labeled_b).all(),
        "Panel I/II mismatch",
    )
    for arm in ["D", "DWE"]:
        j[arm + "_success"] = j[arm + "_success_b"] - j[arm + "_success_a"]
        check(
            j[arm + "_success"].max() <= 1e-10 or j.empty,
            "Extra non-hits cannot improve fixed-list recovery",
        )
    j["change_success"] = j.DWE_success - j.D_success
    out = []
    for study, b in [("ALL", j), *j.groupby("study_id", observed=True)]:
        if b.empty:
            continue
        draws = bootstrap(b, ["D", "DWE", "change"], reps)
        for i, k in enumerate(["D", "DWE", "change"]):
            ci = (
                [np.nan, np.nan]
                if draws is None
                else np.quantile(100 * draws[:, i], [0.025, 0.975])
            )
            out.append(
                dict(
                    study=study,
                    groups=len(b),
                    contrast=k if i < 2 else "DWE_minus_D",
                    panel_II_minus_I_pp=100 * b[k + "_success"].mean(),
                    low_pp=ci[0],
                    high_pp=ci[1],
                )
            )
    return pd.DataFrame(out)

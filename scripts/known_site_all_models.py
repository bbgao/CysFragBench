"""Evaluate the known_site ECFP4 comparisons from the reference run."""

import zipfile

import numpy as np
import pandas as pd
from cys_core import (
    BASE,
    BUDGETS,
    KEY,
    REPS,
    ROOT,
    SEED,
    audit,
    check,
    log,
    path,
    rank,
    read,
    top,
)

OUTPUT = ROOT / "known_site_all_models_v1"
ARMS = [
    "chem_context",
    "full",
    "full_af",
    "esm_replace_window",
    "esm",
    "esm_af",
    "esm_af_coverage",
]
MODELS = ARMS + ["random"]
PAIRS = [(0, j) for j in range(1, len(ARMS))] + [
    (1, 2),
    (1, 4),
    (1, 5),
    (3, 4),
    (4, 5),
    (6, 5),
    (2, 5),
]


def evidence(base, a):
    # Store only positive records here. Never count the current fold as evidence.
    parts = []
    for f, r in a.iterrows():
        log("Reading evidence from fold", f)
        n = h = 0
        for d in pd.read_csv(
            path(base, f),
            usecols=["site_id", "compound_id", "y"],
            chunksize=300000,
            keep_default_na=False,
        ):
            check(d.y.isin([0, 1]).all(), "Invalid outcome")
            n += len(d)
            h += int(d.y.sum())
            parts.append(d.loc[d.y.eq(1), ["site_id", "compound_id"]].assign(fold=f))
        check((n, h) == (r.test, r.test_hits), f"Count mismatch in fold {f}")
    return pd.concat(parts, ignore_index=True)


def matched(base, f, r, seen, scaffolds, compounds, report):
    log("Matching observation IDs and labels in fold", f)
    d = read(base, f, ARMS)
    check(len(d) == r.test and d.y.sum() == r.test_hits, f"Audit mismatch in fold {f}")
    check(seen.isdisjoint(d.index), f"Repeated observation across folds {f}")
    seen.update(d.index)
    for col, old in [("scaffold", scaffolds), ("compound_id", compounds)]:
        values = set(d[col].unique())
        check(old.isdisjoint(values), f"{col} appears in multiple test folds")
        old.update(values)
    check(
        not d.duplicated(KEY + ["compound_id"]).any(),
        f"Duplicate candidate in fold {f}",
    )
    report.append(dict(fold=f, rows=len(d), hits=int(d.y.sum())))
    return d.reset_index(drop=True)


def evaluate(d, f, prior):
    # Keep a row for every group, including all-negative groups.
    g = d.groupby(KEY, observed=True, sort=False)
    t = g.agg(
        n=("y", "size"),
        hits=("y", "sum"),
        protein=("protein", "first"),
        proteins=("protein", "nunique"),
    ).reset_index()
    check(t.proteins.eq(1).all(), "Inconsistent protein mapping")
    for col in KEY + ["protein"]:
        t[col] = t[col].astype(str)
    t["fold"] = f
    t["prior"] = t.site_id.map(prior).fillna(0).astype(int)
    codes = g.ngroup().to_numpy()
    order = np.argsort(codes, kind="stable")
    pos = np.r_[0, t.n.to_numpy().cumsum()]
    y = d.y.to_numpy()
    check(
        np.array_equal(codes[order[pos[:-1]]], np.arange(len(t)))
        and np.array_equal(np.add.reduceat(y[order], pos[:-1]), t.hits.to_numpy()),
        "Group alignment error",
    )
    scores = [d[c].to_numpy() for c in ARMS]
    ap = np.full((len(t), len(ARMS)), np.nan)
    values = np.zeros((len(t), len(BUDGETS), 2, len(MODELS)))
    active = np.flatnonzero(t.hits.to_numpy() > 0)
    for count, i in enumerate(active):
        if count % 1000 == 0:
            log("Fold", f, "ranking groups with hits", count, "of", len(active))
        ix = order[pos[i] : pos[i + 1]]
        labels = y[ix]
        for j in range(len(MODELS)):
            if j == len(ARMS):
                ends, h = np.array([len(ix)]), np.array([labels.sum()])
            else:
                ap[i, j], ends, h = rank(labels, scores[j][ix])
            for b, k in enumerate(BUDGETS):
                if k <= len(ix):
                    values[i, b, :, j] = top(ends, h, k)
    return t, ap, values


def bootstrap(x, protein, reps, rng):
    # All arms and endpoints share the same resampled protein IDs.
    code, levels = pd.factorize(protein)
    m = len(levels)
    if m < 2:
        return np.full((reps, x.shape[1]), np.nan)
    sums = np.zeros((m, x.shape[1]))
    np.add.at(sums, code, x)
    n = np.bincount(code)
    results = []
    for start in range(0, reps, 64):
        idx = rng.integers(m, size=(min(64, reps - start), m))
        weights = np.stack([np.bincount(row, minlength=m) for row in idx]).astype(float)
        results.append((weights @ sums) / (weights @ n)[:, None])
    return np.vstack(results)


def summaries(t, ap, values, reps):
    rng = np.random.default_rng(SEED)
    aps = []
    budgets = []
    paired = []

    def compare(meta, x, proteins, metrics):
        sample = bootstrap(x, proteins, reps, rng)
        avg = x.mean(axis=0)
        for name, offset, scale in metrics:
            for i, j in PAIRS:
                delta = (sample[:, offset + j] - sample[:, offset + i]) * scale
                lo, hi = np.quantile(delta, [0.025, 0.975])
                paired.append(
                    dict(
                        **meta,
                        metric=name,
                        baseline=ARMS[i],
                        candidate=ARMS[j],
                        delta=(avg[offset + j] - avg[offset + i]) * scale,
                        ci_low=lo,
                        ci_high=hi,
                    )
                )

    p = t.prior.to_numpy()
    cohorts = {
        "all": p >= 0,
        "ge1": p >= 1,
        "ge2": p >= 2,
        "ge5": p >= 5,
        "exact1": p == 1,
        "two_to_four": (p >= 2) & (p <= 4),
    }
    for cohort, mask in cohorts.items():
        log("Summarizing", cohort)
        sub = t.loc[mask]
        for study, g in [("ALL", sub), *sub.groupby("study_id")]:
            mixed = g.loc[(g.hits > 0) & (g.hits < g.n)]
            meta = dict(
                cohort=cohort,
                study=study,
                panel="mixed",
                K=0,
                groups=len(mixed),
                sites=mixed.site_id.nunique(),
                proteins=mixed.protein.nunique(),
            )
            x = ap[mixed.index]
            for j, arm in enumerate(ARMS):
                aps.append(
                    dict(
                        **meta,
                        total_groups=len(g),
                        arm=arm,
                        mean_AP=x[:, j].mean() if len(x) else np.nan,
                    )
                )
            if len(x):
                compare(meta, x, mixed.protein, [("AP", 0, 1)])
            for panel, minimum in [("eligible", 0), ("fixed25", 25), ("fixed100", 100)]:
                for b, k in enumerate(BUDGETS):
                    if minimum and k > minimum:
                        continue
                    e = g.loc[g.n >= max(k, minimum)]
                    meta = dict(
                        cohort=cohort,
                        study=study,
                        panel=panel,
                        K=k,
                        groups=len(e),
                        sites=e.site_id.nunique(),
                        proteins=e.protein.nunique(),
                    )
                    v = values[e.index, b]
                    means = (
                        v.mean(axis=0) if len(e) else np.full((2, len(MODELS)), np.nan)
                    )
                    for j, arm in enumerate(MODELS):
                        hits, success = means[:, j]
                        budgets.append(
                            dict(
                                **meta,
                                arm=arm,
                                groups_with_hits=int((e.hits > 0).sum()),
                                mean_hits=hits,
                                precision=hits / k,
                                fraction_ge1=success,
                                EF=hits / means[0, -1] if means[0, -1] > 0 else np.nan,
                            )
                        )
                    if len(e):
                        compare(
                            meta,
                            np.hstack([v[:, 0, :], v[:, 1, :]]),
                            e.protein,
                            [("precision", 0, 1 / k), ("fraction_ge1", len(MODELS), 1)],
                        )
    return {
        "AP": pd.DataFrame(aps),
        "topK": pd.DataFrame(budgets),
        "paired_changes": pd.DataFrame(paired),
    }


NOTES = """Scaffold cross-validation. Each group is study, site, condition and held-out fold.
chem_context = fragment chemistry plus assay context. Every arm includes these.
full adds the sequence window. full_af adds structure to full. esm_replace_window uses ESM alone as site input.
esm adds ESM to full. esm_af adds structure to esm. esm_af_coverage adds availability only to esm.
All predictions use a common test table for each fold.
Prior = distinct positive compound IDs at that site in other folds across studies and conditions.
No chronological ordering. all includes zero prior. ge1/ge2/ge5 are nested thresholds.
exact1, two_to_four and ge5 are mutually exclusive among known sites.
AP uses only mixed-label groups, equal group weights. K=0 denotes AP, no cutoff.
Top K includes no-hit groups. eligible uses n>=K. fixed25 and fixed100 use n>=25 or >=100 at every listed K.
Precision = mean hits/K. fraction_ge1 = fraction recovering at least one hit. Both are fractions.
EF = mean hits divided by expected random hits. Uniform random ordering of tied scores.
Paired changes are candidate minus baseline. Pointwise 95% percentile intervals resample proteins
with all their groups, conditional on fitted models. No correction for multiple comparisons.
Blank metrics indicate no eligible groups or undefined ratios. No uncertainty estimate for <2 proteins.
"""


def main(base=BASE, out=OUTPUT, reps=REPS):
    a, config = audit(base)
    out.mkdir(parents=True, exist_ok=False)
    log("Output", out)
    pos = evidence(base, a)
    seen = set()
    scaffolds = set()
    compounds = set()
    report = []
    parts = []
    for f, r in a.iterrows():
        tr = pos.loc[pos.fold.ne(f)]
        check(len(tr) == r.train_hits, "Training positive counts disagree")
        prior = tr.groupby("site_id").compound_id.nunique()
        d = matched(base, f, r, seen, scaffolds, compounds, report)
        parts.append(evaluate(d, f, prior))
        del d
    del seen
    t = pd.concat([q[0] for q in parts], ignore_index=True)
    ap = np.concatenate([q[1] for q in parts])
    values = np.concatenate([q[2] for q in parts])
    del parts
    tables = summaries(t, ap, values, reps)
    tables["fold_audit"] = pd.DataFrame(report)
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False)
    (out / "methods.txt").write_text(
        NOTES + f"Bootstrap draws {reps}, seed {SEED}.\n", encoding="utf8"
    )
    archive = out / "known_site_all_models_summary.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for file in [*out.glob("*.csv"), out / "methods.txt"]:
            z.write(file, file.name)
    (out / "COMPLETE").write_text("Done")
    print(
        tables["AP"]
        .query("study=='ALL'")
        .pivot(index="arm", columns="cohort", values="mean_AP")
        .round(5)
    )
    log("Finished", archive)
    return tables


if __name__ == "__main__":
    main()

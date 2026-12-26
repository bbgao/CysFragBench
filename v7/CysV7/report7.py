"""Fixed-budget paired analyses using out-of-fold predictions only."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import numpy as np
import pandas as pd
from datetime import datetime

# Shared with the standalone repair utility so new runs and old caches use
# exactly the same endpoint labels, tie handling and paired resampling.
from repair_threshold_v7 import (
    KEY, check, sha as digest, chance, top, grouped, scopes, select, contrasts, threshold,
)

HERE = Path(__file__).resolve().parent


def log(*args):
    print(datetime.now().strftime("%H:%M:%S"), *args, flush=True)


def read_fold(a, f, arms):
    from worker7 import read, valid, panelpath, path

    p = panelpath(a, f)
    check(valid(p), "Missing panel")
    sig = read(p.with_suffix(".json"))["order"]
    t = pd.read_csv(
        p, keep_default_na=False, dtype={k: "category" for k in KEY + ["protein"]}
    )
    check(
        t.fold.eq(f).all() and t.strict.dtype == bool and t.prior.gt(0).all(),
        "Invalid panel metadata",
    )
    more = {}
    for u in arms:
        q = path(a, f, u)
        check(valid(q), "Missing " + str(q))
        meta = read(q.with_suffix(".json"))
        check(
            (meta["order"], meta["arm"], meta["fold"]) == (sig, u, f),
            "Mismatched candidate IDs",
        )
        with np.load(q, allow_pickle=False) as obj:
            more[u] = obj["score"]
            if u.startswith("S_"):
                more["mask_" + u] = obj["change"]
    if more:
        t = pd.concat([t, pd.DataFrame(more)], axis=1)
    return t


def reference(g, panel, arms, preview):
    if preview:
        return
    rows = pd.read_csv(HERE / "anchors.csv")
    for r in rows[rows.panel == panel].itertuples():
        x = g if r.study == "ALL" else g.loc[g.study_id.eq(r.study)]
        check(
            (len(x), x.n.sum(), x.hits.sum()) == (r.groups, r.candidates, r.hits),
            f"Panel {panel} eligibility mismatch for {r.study}",
        )
        if r.arm in [*arms, "random"]:
            check(
                abs(100 * x[r.arm].mean() - r.success_pct) < 1e-6,
                f"Archived {panel} {r.study} {r.arm} Success@5 mismatch. Check input order, packages and cached predictions.",
            )


def verify_panels(a):
    for panel in ["III", "I"]:
        groups = pd.concat(
            [grouped(select(read_fold(a, f, []), panel == "I"), []) for f in range(5)],
            ignore_index=True,
        )
        reference(groups, panel, [], a.preview)
        log("Panel", panel, len(groups), "groups", groups.n.sum(), "candidates")


def fold_results(g, panel):
    out = []
    for study, x in scopes(g):
        for f, z in x.groupby("fold"):
            effect = z.DWE - z.D
            out.append(
                dict(
                    panel=panel,
                    study=study,
                    fold=f,
                    groups=len(z),
                    hit_groups=z.hits.gt(0).sum(),
                    random_pct=z.random.mean() * 100,
                    D_pct=z.D.mean() * 100,
                    DWE_pct=z.DWE.mean() * 100,
                    delta_pp=effect.mean() * 100,
                    net_successes=effect.sum(),
                )
            )
    return out


def shuffle(g, arms, panel, reps):
    audit = []
    rows = []
    seeds = [u for u in arms if u.startswith("S_")]
    common = np.ones(len(g), bool)
    for u in seeds:
        m = g["mask_" + u].to_numpy(dtype=int)
        changed = (m & 6) != 0
        common &= changed
        for f, q in [("pooled", g), *g.groupby("fold")]:
            for study, x in scopes(q):
                v = x["mask_" + u].to_numpy(dtype=int)
                for label, k in [
                    ("singleton", (v & 1) > 0),
                    ("window_same", (v & 2) == 0),
                    ("esm_same", (v & 4) == 0),
                    ("both_same", (v & 6) == 0),
                ]:
                    audit.append(
                        dict(
                            panel=panel,
                            study=study,
                            fold=f,
                            base_seed=u[2:],
                            criterion=label,
                            groups=len(x),
                            affected_groups=k.sum(),
                            sites=x.site_id.nunique(),
                            sites_ever_affected=x.site_id[k].nunique(),
                            site_folds=len(x.drop_duplicates(["site_id", "fold"])),
                            affected_site_folds=len(
                                x.loc[k].drop_duplicates(["site_id", "fold"])
                            ),
                        )
                    )
        for label, x in [("all", g), ("changed", g.loc[changed])]:
            rows.extend(
                contrasts(
                    x,
                    [("D", u), (u, "DWE")],
                    reps,
                    panel=panel,
                    subset=label,
                    base_seed=u[2:],
                )
            )
    g["shuffle_mean"] = g[seeds].mean(axis=1)
    g["changed_all"] = common
    for label, x in [("all", g), ("changed_every_seed", g.loc[common])]:
        rows.extend(
            contrasts(
                x,
                [("D", "shuffle_mean"), ("shuffle_mean", "DWE")],
                reps,
                panel=panel,
                subset=label,
                base_seed="mean",
            )
        )
    return rows, audit


def series(t, g, panel, reps):
    # Only groups containing the removed scaffold can change. Groups with no hit
    # have zero success but still affect the denominator if they lose eligibility.
    t = t.copy()
    t["gi"] = np.repeat(np.arange(len(g)), g.n.to_numpy())
    start = np.r_[0, np.cumsum(g.n.to_numpy())]
    y = t.y.to_numpy()
    s = t.series.to_numpy()
    da = t.D.to_numpy()
    db = t.DWE.to_numpy()
    old = (g.DWE - g.D).to_numpy()
    counts = (
        t.groupby(["series", "gi"], sort=False, observed=True)
        .size()
        .rename("lost")
        .reset_index()
    )
    ns = g.n.to_numpy()
    hits = g.hits.to_numpy()
    rows = []
    cum = []
    for study, x in scopes(g):
        ids = x.index.to_numpy()
        member = np.zeros(len(g), bool)
        member[ids] = True
        vals = counts.loc[member[counts.gi.to_numpy()]]
        total = old[ids].sum()
        part = []
        for sc, v in vals.groupby("series"):
            idx = v.gi.to_numpy()
            drop = ns[idx] - v.lost.to_numpy() < 25
            survivors = idx[~drop]
            net = total - old[idx[drop]].sum()
            n = len(ids) - drop.sum()
            if not n:
                continue
            delta = 0.0
            for i in survivors[hits[survivors] > 0]:
                z = slice(start[i], start[i + 1])
                k = s[z] != sc
                delta += top(y[z][k], db[z][k]) - top(y[z][k], da[z][k]) - old[i]
            part.append(
                dict(
                    panel=panel,
                    study=study,
                    series=int(sc),
                    affected_groups=len(idx),
                    dropped_groups=drop.sum(),
                    groups=n,
                    original_pp=100 * total / len(ids),
                    same_groups_before_pp=100 * net / n,
                    after_pp=100 * (net + delta) / n,
                    loss_pp=-100 * delta / n,
                )
            )
        part.sort(key=lambda r: (-r["loss_pp"], r["series"]))
        rows.extend(part)
        for k in [1, 3, 5]:
            chosen = [r["series"] for r in part if r["loss_pp"] > 0][:k]
            if len(chosen) != k:
                continue
            keep = t.gi.isin(ids) & ~t.series.isin(chosen)
            u = t.loc[keep]
            u = u.loc[u.groupby("gi").gi.transform("size") >= 25].reset_index(drop=True)
            if not len(u):
                continue
            z = grouped(u, ["D", "DWE"])
            z["before_gain"] = old[u.gi.unique()]
            z["after_gain"] = z.DWE - z.D
            # Outcome-selected exclusions are descriptive, with no inferential intervals.
            cum.append(
                dict(
                    panel=panel,
                    study=study,
                    removed=k,
                    series_ids="|".join(map(str, chosen)),
                    groups=len(z),
                    same_groups_before_pp=100 * z.before_gain.mean(),
                    after_pp=100 * z.after_gain.mean(),
                )
            )
    return rows, cum


def analyze(a, task, arms, fs):
    log("Evaluating", task)
    t = pd.concat([read_fold(a, f, arms) for f in fs], ignore_index=True)
    summary = {}
    main = []
    folds = []
    audits = []
    sens = []
    cum = []
    spread = []
    coverage = []
    for panel in (["III"] if task == "threshold" else ["III", "I"]):
        log("Ranking panel", panel)
        sub = select(t, panel == "I")
        g = grouped(sub, arms)
        if task != "pilot":
            reference(g, panel, arms, a.preview)
        elif not a.preview and panel == "I":
            from revision_data import TARGET

            r = TARGET.loc[0]
            check(
                len(g) == r.groups
                and abs(g.D.mean() - r.baseline_success) < 1e-7
                and abs(g.DWE.mean() - r.candidate_success) < 1e-7,
                "Pilot reference mismatch",
            )
        if task in ("pilot", "measured", "threshold"):
            for study, x in scopes(g):
                coverage.append(
                    dict(
                        panel=panel,
                        study=study,
                        evaluation_CR=4,
                        groups=len(x),
                        candidates=x.n.sum(),
                        hits=x.hits.sum(),
                        hit_groups=x.hits.gt(0).sum(),
                        random_pct=x.random.mean() * 100,
                    )
                )
        if task in ("pilot", "measured"):
            folds.extend(fold_results(g, panel))
            pairs = [
                ("random", "D"),
                ("D", "DWE"),
                ("D", "DW"),
                ("D", "DE"),
                ("DW", "DWE"),
                ("DE", "DWE"),
                ("D", "CAT"),
                ("CAT", "DWE"),
            ]
            main.extend(contrasts(g, pairs, a.reps, panel=panel))
        elif task == "threshold":
            g, main = threshold(sub, arms, a.reps)
            for study, x in scopes(g):
                coverage.append(
                    dict(
                        panel=panel,
                        study=study,
                        evaluation_CR=2,
                        groups=len(x),
                        candidates=x.n.sum(),
                        hits=x.hits2.sum(),
                        hit_groups=x.hits2.gt(0).sum(),
                        random_pct=x.random_CR2.mean() * 100,
                    )
                )
        elif task == "warhead":
            for cls in ["chloroacetamide", "acrylamide_family"]:
                u = select(sub, False, cls)
                if u.empty:
                    log("No eligible groups", panel, cls)
                    continue
                z = grouped(u, arms)
                main.extend(
                    contrasts(
                        z,
                        [("random", "D"), ("D", "DWE")],
                        a.reps,
                        panel=panel,
                        warhead=cls,
                    )
                )
                z.to_csv(a.out / "local" / f"{task}_{panel}_{cls}.csv.gz", index=False)
        elif task == "shuffle":
            b, au = shuffle(g, arms, panel, a.reps)
            main.extend(b)
            audits.extend(au)
            for study, x in scopes(g):
                values = [
                    100 * (x.DWE - x[u]).mean() for u in arms if u.startswith("S_")
                ]
                spread.append(
                    dict(
                        panel=panel,
                        study=study,
                        seeds=len(values),
                        mean_pp=np.mean(values),
                        min_pp=min(values),
                        max_pp=max(values),
                        sd_pp=np.std(values, ddof=1) if len(values) > 1 else np.nan,
                    )
                )
        elif task == "series":
            b, z = series(sub, g, panel, a.reps)
            sens.extend(b)
            cum.extend(z)
        g.to_csv(a.out / "local" / f"{task}_{panel}.csv.gz", index=False)
    for suffix, values in [
        ("paired", main),
        ("coverage", coverage),
        ("folds", folds),
        ("retention", audits),
        ("spread", spread),
        ("deletions", sens),
        ("cumulative", cum),
    ]:
        if values:
            summary[suffix] = pd.DataFrame(values)
    check(summary, "No eligible groups for " + task)
    target = a.out / "reports" / task
    target.mkdir(exist_ok=True)
    manifest = {}
    for key, df in summary.items():
        dest = target / (key + ".csv")
        df.to_csv(dest, index=False)
        manifest[key] = digest(dest)
        if key == "paired":
            print(
                df[df.study == "ALL"].head(10).round(5).to_string(index=False),
                flush=True,
            )
    from worker7 import save

    save(
        target / "complete.json",
        dict(
            task=task,
            files=manifest,
            arms=arms,
            reps=a.reps,
            folds=list(fs),
            preview=a.preview,
        ),
    )
    log("Completed", task)


def bundle(out):
    manifest = sorted((out / "reports").glob("*/complete.json"))
    check(manifest, "No completed reports yet")
    done = []
    tmp = out / "v7_summary.part"
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for p in manifest:
            rec = json.loads(p.read_text())
            done.append(rec["task"])
            z.write(p, "reports/" + p.parent.name + "/" + p.name)
            for k, h in rec["files"].items():
                q = p.parent / (k + ".csv")
                check(digest(q) == h, "Report changed " + str(q))
                z.write(q, "reports/" + p.parent.name + "/" + q.name)
        for filename in ["settings.json", "cohort.csv", "threshold_audit.csv"]:
            if (out / filename).exists():
                z.write(out / filename, filename)
        for p in sorted((out / "cache").glob("*.json")):
            z.write(p, "provenance/" + p.name)
        z.writestr("tasks.txt", "Completed tasks only\n" + "\n".join(done))
    tmp.replace(out / "v7_summary.zip")
    log("Saved", out / "v7_summary.zip", "tasks:", done)

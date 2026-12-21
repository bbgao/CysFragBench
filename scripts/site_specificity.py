"""Evaluate the contribution of site features for two fragment representations."""

import argparse
import gc
import importlib.metadata as metadata
import json
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cys_core
from cys_core import (
    AF,
    ARCHIVE_ARMS,
    ARMS,
    BASE,
    BUDGETS,
    CATS,
    CHEM,
    DESCRIPTORS,
    ESM,
    FASTA,
    JOBS,
    KEY,
    LABELS,
    MERGED,
    META,
    MODELS,
    NUM,
    OUT,
    PAIRS,
    PATTERNS,
    PREVIOUS,
    REPS,
    SEED,
    SPECS,
    TASK,
    FeatureStore,
    audit,
    check,
    digest,
    features,
    load_previous,
    load_sites,
    log,
    metrics,
    observations,
    predict,
    rank,
    top,
    validate_reference,
    verify_alignment,
)

# Matched controls, incremental ESM/AF contrasts, and comparisons across chemistries.


"""Outcome-independent reagent and residue features. IDs are exact and one-based."""
import hashlib
import re

import numpy as np
import pandas as pd

assert all(PATTERNS)


def evaluate(d, f, prior, collect=None):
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
        if (
            collect is not None
            and t.prior.iat[i] >= 1
            and len(ix) >= 25
            and labels.min() == 0
        ):
            collect(ix, labels, scores)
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
                        baseline_value=avg[offset + i] * scale,
                        candidate_value=avg[offset + j] * scale,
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


# --- Molfeat and benchmark extensions ---


def report_features(blocks):
    return pd.DataFrame(
        [
            dict(
                arm=k,
                compounds=v.shape[0],
                fragment_columns=v.shape[1],
                mean_nonzero=v.nnz / v.shape[0],
                empty_fingerprints=int((np.diff(v.indptr) == 0).sum()),
                max_value=float(v.max()),
            )
            for k, v in blocks.items()
        ]
    )


def parameters():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["check", "run", "status"], default=TASK)
    for name, v in [
        ("merged", MERGED),
        ("base", BASE),
        ("fasta", FASTA),
        ("out", OUT),
        ("previous", PREVIOUS),
        ("esm", ESM),
        ("af", AF),
    ]:
        p.add_argument("--" + name, type=Path, default=v)
    p.add_argument("--jobs", type=int, default=JOBS)
    p.add_argument("--reps", type=int, default=REPS)
    return p.parse_args()


def file_sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def manifest(args, cfg, folds):
    log("Validating original input checksums")
    source = json.loads((args.base / "manifest.json").read_text(encoding="utf8"))
    hashes = {}
    for path_in in [
        args.fasta,
        *[
            args.merged / n
            for n in [
                "compounds.csv",
                "site_annotations.csv.gz",
                "ml_condition_training.csv.gz",
            ]
        ],
    ]:
        h = digest(path_in)
        check(
            h in source["input_sha256"].values(),
            f"Input changed since original benchmark: {path_in}",
        )
        hashes[path_in.name] = h
    # TASK is the only line normally changed between Spyder runs.
    code = Path(__file__).read_text(encoding="utf8")
    code = re.sub(r"(?m)^TASK *=.*$", "", code)
    return dict(
        core_sha256=digest(Path(cys_core.__file__)),
        code_sha256=file_sha_text(code),
        base=str(args.base.resolve()),
        input_sha256=hashes,
        versions={
            pkg: metadata.version(pkg)
            for pkg in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "rdkit",
                "lightgbm",
                "molfeat",
                "datamol",
            ]
        },
        python=sys.version,
        reference_versions=source["versions"],
        jobs=args.jobs,
        folds=list(folds.index),
        split_audit_sha256=digest(args.base / "split_audit.csv"),
        reference_config=cfg,
        fingerprints=SPECS,
        physchem16=DESCRIPTORS,
        arms=ARMS,
        bootstrap_reps=args.reps,
        bootstrap_seed=SEED,
    )


def save_json(file, obj):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    tmp.replace(file)


def checkpoint(out, f, arm, store, frag, tr, te, seed, jobs):
    dest = out / f"fold{f}_{arm}.npy"
    record = dest.with_suffix(".json")
    if record.exists():
        info = json.loads(record.read_text())
        check(
            dest.exists() and digest(dest) == info["sha256"],
            f"Corrupt checkpoint {dest}",
        )
        check(info["fold"] == f and info["arm"] == arm, "Checkpoint key mismatch")
        pred = np.load(dest, allow_pickle=False)
        log("Resuming from", dest.name)
    else:
        start = time.perf_counter()
        pred = predict(store, frag, tr, te, seed, jobs)
        check(
            np.isfinite(pred).all() and pred.shape == (len(te),), "Invalid model output"
        )
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as handle:
            np.save(handle, pred, allow_pickle=False)
        tmp.replace(dest)
        info = dict(
            fold=f,
            arm=arm,
            seconds=round(time.perf_counter() - start, 2),
            sha256=digest(dest),
        )
        save_json(record, info)
        log("Saved", dest.name, "in", info["seconds"], "seconds")
    check(
        pred.shape == (len(te),) and np.isfinite(pred).all(),
        "Incorrect prediction array",
    )
    return pred, info


# ---------- Site vectors and identical-fold checks ----------


# ---------- Opposite preferences for the same pair of held-out fragments ----------
def reversal_collector(pred):
    # In each known-site panel compare all observed hit vs nonhit pairs.
    # Retain a pair only when each fragment wins experimentally at some site.
    # The two directions have equal weight, even if one hit is much more common.
    site_comp = pd.factorize(pred.compound_id)[0]
    ctx, levels = pd.factorize(
        pd.MultiIndex.from_frame(pred[["study_id", "condition_id"]])
    )
    parts = []

    def collect(ix, labels, scores):
        hit = ix[labels == 1]
        miss = ix[labels == 0]
        u = np.repeat(hit, len(miss))
        v = np.tile(miss, len(hit))
        left, right = site_comp[u], site_comp[v]
        parts.append(
            np.column_stack(
                [
                    ctx[u],
                    np.minimum(left, right),
                    np.maximum(left, right),
                    (left < right).astype(int),
                    *[np.sign(s[u] - s[v]) for s in scores],
                ]
            ).astype(np.int32)
        )

    def finish(f):
        cols = ["study", "condition", "fold", "pair_contexts", "site_pair_rows", *ARMS]
        if not parts:
            return pd.DataFrame(columns=cols)
        tab = pd.DataFrame(
            np.concatenate(parts), columns=["ctx", "lo", "hi", "direction", *ARMS]
        )
        parts.clear()
        keys = ["ctx", "lo", "hi"]
        cells = tab.groupby(keys + ["direction"], observed=True, sort=False)
        wins = cells[ARMS].mean().mul(0.5).add(0.5)
        wins["rows"] = cells.size()
        both = wins.groupby(level=keys)
        result = both[ARMS].mean()
        result["site_pair_rows"] = both.rows.sum()
        result = result.loc[both.size() == 2]
        if result.empty:
            return pd.DataFrame(columns=cols)
        check(
            np.allclose(result[[ARMS[0], ARMS[4]]], 0.5),
            "Fragment control changed rank across sites",
        )
        report = []
        for code, g in result.groupby(level="ctx"):
            study, condition = levels[code]
            report.append(
                dict(
                    study=study,
                    condition=condition,
                    fold=f,
                    pair_contexts=len(g),
                    site_pair_rows=int(g.site_pair_rows.sum()),
                    **g[ARMS].mean().to_dict(),
                )
            )
        return pd.DataFrame(report, columns=cols)

    return collect, finish


def reversal_table(parts):
    rows = []
    if not any(len(q) for q in parts):
        return pd.DataFrame(
            columns=[
                "study",
                "arm",
                "pair_contexts",
                "site_pair_rows",
                "balanced_accuracy",
            ]
        )
    r = pd.concat([q for q in parts if len(q)], ignore_index=True)
    for study, g in [("ALL", r), *r.groupby("study")]:
        for name in ARMS:
            rows.append(
                dict(
                    study=study,
                    arm=name,
                    pair_contexts=g.pair_contexts.sum(),
                    site_pair_rows=g.site_pair_rows.sum(),
                    balanced_accuracy=np.average(g[name], weights=g.pair_contexts),
                )
            )
    return pd.DataFrame(rows)


def window_crosscheck(tables, previous):
    rows = []
    for name, cols, measures in [
        ("AP", ["cohort", "study", "panel", "K", "arm"], ["mean_AP"]),
        (
            "topK",
            ["cohort", "study", "panel", "K", "arm"],
            ["precision", "fraction_ge1"],
        ),
    ]:
        archived = pd.read_csv(previous / (name + ".csv"))
        archived = archived.loc[archived.arm.isin(CHEM)].set_index(cols).sort_index()
        current = tables[name].copy()
        current = current.loc[current.arm.isin([k + "__window" for k in CHEM])].copy()
        current["arm"] = current.arm.str.replace("__window", "", regex=False)
        current = current.set_index(cols).sort_index()
        check(
            archived.index.equals(current.index),
            name + " window comparison failed on group keys",
        )
        for col in measures + ["groups", "sites", "proteins"]:
            x = archived[col].to_numpy()
            y = current[col].to_numpy()
            check(
                np.allclose(x, y, atol=1e-10, rtol=0, equal_nan=True),
                f"Window discrepancy in {name} {col}",
            )
            rows.append(
                dict(
                    table=name,
                    metric=col,
                    max_difference=np.nanmax(np.abs(x - y))
                    if np.isfinite(x).any()
                    else np.nan,
                )
            )
    return pd.DataFrame(rows)


def folds_summary(t, values):
    rows = []
    sub = t[(t.prior >= 1) & (t.n >= 25)]
    for f, fold in sub.groupby("fold"):
        for study, g in [("ALL", fold), *fold.groupby("study_id")]:
            x = values[g.index, 0, 1, :].mean(0)
            for i, j in PAIRS:
                rows.append(
                    dict(
                        study=study,
                        fold=f,
                        groups=len(g),
                        baseline=ARMS[i],
                        candidate=ARMS[j],
                        baseline_success=x[i],
                        candidate_success=x[j],
                        delta_pp=100 * (x[j] - x[i]),
                    )
                )
    return pd.DataFrame(rows)


def finalize(args, parts, rev, stats, records, report):
    out = args.out
    log("Summarizing paired rankings across folds")
    t = pd.concat([u[0] for u in parts], ignore_index=True)
    ap = np.concatenate([u[1] for u in parts])
    values = np.concatenate([u[2] for u in parts])
    parts.clear()
    tables = summaries(t, ap, values, args.reps)
    tables["window_check"] = window_crosscheck(tables, args.previous)
    tables["fold_audit"] = pd.DataFrame(report)
    tables["metrics"] = pd.DataFrame(stats)
    tables["timing"] = pd.DataFrame(records)
    tables["reversals"] = reversal_table(rev)
    tables["reversals_by_fold"] = pd.concat(
        [q for q in rev if len(q)] or [rev[0]], ignore_index=True
    )
    tables["primary_by_fold"] = folds_summary(t, values)
    pairs = tables["paired_changes"]
    primary = pairs.query(
        "cohort=='ge1' and panel=='fixed25' and K==5 and metric=='fraction_ge1'"
    ).copy()
    primary = primary[
        primary.baseline.str.endswith("__fragment")
        & ~primary.candidate.str.endswith("__fragment")
    ].copy()
    for k in ["delta", "ci_low", "ci_high"]:
        primary[k + "_pp"] = primary[k] * 100
    primary["extra_successes_per_1000"] = 1000 * primary.delta
    tables["primary"] = primary
    for name, table in tables.items():
        if "study" in table:
            table["study_label"] = table.study.replace(LABELS)
        table.to_csv(out / (name + ".csv"), index=False)
    (out / "methods.txt").write_text(
        NOTES + f"\nBootstrap replicates {args.reps}. Seed {SEED}.\n", encoding="utf8"
    )
    dest = out / "site_specificity_summary.zip"
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in [
            *(name + ".csv" for name in tables),
            "methods.txt",
            "manifest.json",
            "cohort_counts.csv",
        ]:
            z.write(out / name, name)
    tmp.replace(dest)
    (out / "COMPLETE").write_text("Done")
    print(
        primary.loc[
            primary.study.eq("ALL"),
            [
                "baseline",
                "candidate",
                "baseline_value",
                "candidate_value",
                "delta_pp",
                "ci_low_pp",
                "ci_high_pp",
            ],
        ]
        .round(6)
        .to_string(index=False)
    )
    log("Finished", dest)


def main(args):
    out = args.out
    if args.task == "status":
        files = sorted(out.glob("fold*_*.json"))
        log("New fits saved", len(files))
        for file in files:
            log(file.stem, json.loads(file.read_text())["seconds"], "seconds")
        log("Summary complete", (out / "COMPLETE").exists())
        return
    check(args.jobs > 0 and args.reps > 1, "Check jobs and bootstrap draws")
    check((args.previous / "COMPLETE").is_file(), "Missing completed molfeat_window_v1")
    previous = json.loads((args.previous / "manifest.json").read_text(encoding="utf8"))
    fold_table, cfg = audit(args.base)
    check(
        not cfg.get("max_train") and not cfg.get("assay_system"),
        "Need all eligible training data",
    )
    check(
        args.esm.is_file() and args.af.is_file(),
        f"Missing cache. Check {args.esm} and {args.af}",
    )
    config = manifest(args, cfg, fold_table)
    for key in (
        "folds",
        "input_sha256",
        "split_audit_sha256",
        "fingerprints",
        "physchem16",
        "versions",
    ):
        check(
            config[key] == previous[key],
            f"Molfeat {key} differs. Use the same environment and original files.",
        )
    check(previous["arms"] == ARCHIVE_ARMS, "Unexpected archive arms")
    config.update(
        esm_sha256=digest(args.esm),
        af_sha256=digest(args.af),
        previous_sha256=digest(args.previous / "manifest.json"),
        projection_dim=64,
        projection_seed=314,
    )
    for k in ("high", "low", "radius", "seed", "folds"):
        check(cfg[k] == previous["reference_config"][k], f"Original {k} changed")
    out.mkdir(parents=True, exist_ok=True)
    mp = out / "manifest.json"
    if mp.exists():
        saved = json.loads(mp.read_text(encoding="utf8"))
        check(
            all(saved.get(k) == v for k, v in config.items()),
            "Changed settings or inputs. Use original settings or fresh --out.",
        )
        if (out / "COMPLETE").exists() and (
            out / "site_specificity_summary.zip"
        ).is_file():
            log("Already complete", out / "site_specificity_summary.zip")
            return
    else:
        check(not any(out.iterdir()), "Choose a fresh output directory")
        save_json(mp, config)
    log("Rebuilding the same input cohort and checking saved window scores")
    settings = SimpleNamespace(
        merged=args.merged,
        fasta=args.fasta,
        radius=cfg["radius"],
        high=cfg["high"],
        low=cfg["low"],
    )
    store = FeatureStore(settings, out)
    compounds = pd.read_csv(args.merged / "compounds.csv", keep_default_na=False)
    compounds = compounds[compounds.structure_valid.astype(str).str.lower().eq("true")]
    blocks = features(compounds, store.chem, store.blocks)
    config["site_cache"] = load_sites(store, args)
    d = observations(settings, store, out)
    check(
        (
            d.groupby(["study_id", "condition_id"], observed=True)[CATS + NUM].nunique(
                dropna=False
            )
            <= 1
        )
        .all()
        .all(),
        "Assay context varies within a study-condition",
    )
    folds, old = validate_reference(d, args.base, fold_table)
    del old
    alignment, report = verify_alignment(args, d, folds, blocks, store, fold_table)
    config.update(alignment=alignment, window_sources=report)
    if "alignment" in json.loads(mp.read_text()):
        check(
            json.loads(mp.read_text()) == config,
            "Previous caches changed. Choose a fresh --out.",
        )
    else:
        save_json(mp, config)
    log("All folds, observation IDs, features and cached window predictions verified")
    if args.task == "check":
        log("Check passed. No training requested.")
        return
    records = []
    parts = []
    rev = []
    stats = []
    for f, r in fold_table.iterrows():
        mask = folds == int(f)
        tr = d.loc[~mask]
        te = d.loc[mask]
        check(
            len(tr) == r.train and tr.y.sum() == r.train_hits and tr.y.nunique() == 2,
            "Training mismatch",
        )
        prior = (
            tr.loc[tr.y.eq(1)].groupby("site_id", observed=True).compound_id.nunique()
        )
        pred = te[META + ["y"]].reset_index(drop=True)
        studies = [
            ("ALL", slice(None)),
            *te.groupby("study_id", observed=True).indices.items(),
        ]
        log("Fold", f, "train", len(tr), "test", len(te))
        for arm in ARMS:
            chem, store.mode = arm.split("__")
            log("Fold", f, arm)
            if store.mode == "window":
                p, _ = load_previous(args.previous, f, chem, len(te))
                log("Using previous window scores")
            else:
                log(
                    "New fit or checkpoint", len(records) + 1, "of", 6 * len(fold_table)
                )
                p, info = checkpoint(
                    out, f, arm, store, blocks[chem], tr, te, cfg["seed"], args.jobs
                )
                records.append(info)
            pred[arm] = p
            if store.mode == "fragment":
                constant = pred.groupby(
                    ["study_id", "condition_id", "compound_id"], observed=True
                )[arm].nunique()
                check(constant.eq(1).all(), "Fragment-only scores vary across sites")
            for study, ix in studies:
                stats.append(
                    dict(
                        fold=f,
                        study=study,
                        arm=arm,
                        **metrics(te.y.to_numpy()[ix], p[ix]),
                    )
                )
            pd.DataFrame(stats).to_csv(out / "metrics_so_far.csv", index=False)
            gc.collect()
        del tr, te
        collect, finish = reversal_collector(pred)
        parts.append(evaluate(pred, f, prior, collect))
        rev.append(finish(f))
        del pred, collect, finish
    del d
    finalize(args, parts, rev, stats, records, report)


NOTES = """Site-specific ranking on the original scaffold folds. Both fragment families
include warhead flags and assay context. The fragment control omits all site
inputs. Window scores come from the matched Molfeat predictions. window_esm
adds ESM projected to 64 columns and window_esm_af also adds the AF vector,
including availability. No Biggs outcomes used. No separate ligandability model.

Primary.csv compares each site-aware model to the matched fragment control.
Primary readout is top-five success for ge1 fixed25. Every group is study,
condition, cysteine site and held-out fold with equal weight. Include groups
with zero hits. Fixed25 requires at least 25 measured held-out candidates,
not exactly 25. Prior counts distinct positive training compounds at this site
across all training studies and conditions. No held-out labels determine
prior eligibility. There is no chronological restriction. ge1/ge2/ge5 are
nested. exact1/two_to_four/ge5 are disjoint within a fold. K=0 denotes AP
on mixed-label groups only. Top-K ties use expected outcomes under random
ordering. Precision = mean hits/K. EF = mean hits relative to random.
Deltas are candidate minus baseline in fractional units, _pp in percentage
points. Confidence intervals are paired percentile bootstrap intervals by
protein, conditional on fitted models, no multiplicity adjustment. Sparse
subgroups can have missing intervals. These are exploratory comparisons
after descriptor selection on these data. Review primary_by_fold.csv too.

Reversals is a descriptive challenge subset. For each fragment pair in the
same study, condition and test fold, retain sites from ge1 fixed25 with exactly
one hit among the two fragments. Require sites supporting both directions.
Score 1 for ranking the active fragment higher, 0 for lower, 0.5 for a tie.
Average sites within each direction, then weight the two directions equally,
then average pair-contexts equally. Any site-independent ranking gives 0.50.
This uses test labels to define a challenge set only. It is not a prospective
success rate. Repeated sites and fragments are dependent. No inferential CI.
Site-sensitive ranking alone does not establish physical binding mechanisms.
Study labels are presentation aliases only. Global metrics are per fold.
Saved score vectors follow the exact order of the previous ids_<fold>.csv.gz.
"""
if __name__ == "__main__":
    main(parameters())

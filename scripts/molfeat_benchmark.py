"""Compare ten fragment representations with a sequence window."""

from pathlib import Path

import cys_core
from cys_core import (
    BASE,
    BUDGETS,
    DESCRIPTORS,
    FASTA,
    ID,
    JOBS,
    KEY,
    MERGED,
    META,
    PATTERNS,
    REPS,
    ROOT,
    SEED,
    SPECS,
    TASK,
    FeatureStore,
    audit,
    check,
    chemistry,
    digest,
    features,
    log,
    metrics,
    observations,
    path,
    predict,
    rank,
    top,
    validate_reference,
)

OUT = ROOT / "molfeat_window_v1"

import argparse
import gc
import importlib.metadata as metadata
import json
import sys
import time
import zipfile
from types import SimpleNamespace

ARMS = list(SPECS) + ["physchem16", "ecfp4_physchem16"]
MODELS = ARMS + ["random"]
PAIRS = [(0, j) for j in range(1, len(ARMS))]


"""Outcome-independent reagent and residue features. IDs are exact and one-based."""
import hashlib
import re

import numpy as np
import pandas as pd

assert all(PATTERNS)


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


NOTES = """Development benchmark on the archived scaffold partitions. Each arm is refitted.
Fixed features: original warhead indicators, validated sequence window and assay context.
ecfp4 = chiral Morgan radius 2. See manifest for each fragment specification.
Primary suggested comparison: ge1, fixed25, K=5, fraction_ge1. Also examine precision,
enrichment, AP and per-study results. Select independently before external testing.
Groups: study x site x condition x test fold. All groups have equal weight.
Prior = distinct positive training compounds for this site across conditions/studies.
No chronology. ge1/ge2/ge5 are nested. exact1/two_to_four/ge5 are disjoint.
AP uses mixed-label groups only. Global metrics are separate, by fold.
Top K includes zero-hit groups. eligible requires n>=K. fixed25/fixed100 require
n>=25/100 for each displayed K. Uniform random order within ties.
precision = mean hits/K. fraction_ge1 = probability of recovering at least one hit.
EF = mean hits relative to random. Scores are ranking scores, not calibrated probabilities.
Paired deltas = candidate minus ecfp4. Protein bootstrap 95% pointwise percentile
intervals conditional on fitted models. No multiple-comparison correction.
Missing cells mean no data, undefined ratios, or fewer than two proteins for intervals.
"""


def parameters():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["check", "run", "status"], default=TASK)
    for name, v in [("merged", MERGED), ("base", BASE), ("fasta", FASTA), ("out", OUT)]:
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
        pred = np.load(dest, allow_pickle=False)
        log("Resuming from", dest.name)
    else:
        start = time.perf_counter()
        pred = predict(store, frag, tr, te, seed, jobs)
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


def main(args):
    out = args.out
    if args.task == "status":
        for p in sorted(out.glob("fold*_*.json")):
            print(p.stem, json.loads(p.read_text())["seconds"], "seconds")
        log("Complete:", (out / "COMPLETE").exists())
        return
    check(args.jobs > 0 and args.reps > 0, "Use positive jobs and bootstrap reps")
    fold_table, cfg = audit(args.base)
    check(
        not cfg.get("assay_system") and not cfg.get("max_train"),
        "Require original full training set",
    )
    check(
        "full" in cfg["arms"].split(",") and "lightgbm" in cfg["methods"].split(","),
        "Missing baseline",
    )
    for f in fold_table.index:
        check(path(args.base, f).is_file(), f"Missing reference fold {f}")
    log(
        "Interpreter",
        sys.executable,
        "Molfeat",
        metadata.version("molfeat"),
        "LightGBM",
        metadata.version("lightgbm"),
    )
    log(
        "Reference folds",
        len(fold_table),
        "rows",
        int(fold_table.test.sum()),
        "hits",
        int(fold_table.test_hits.sum()),
    )
    check(args.fasta.is_file(), str(args.fasta))
    compounds = pd.read_csv(args.merged / "compounds.csv", keep_default_na=False)
    compounds = compounds[compounds.structure_valid.astype(str).str.lower().eq("true")]
    check(compounds.compound_id.is_unique, "Duplicate valid compounds")
    chem, original = chemistry(compounds)
    blocks = features(compounds, chem, original)
    table = report_features(blocks)
    print(table.round(3).to_string(index=False))
    log("Chiral and achiral Morgan match RDKit. Count fingerprint support verified.")
    if args.task == "check":
        log(
            "Feature check passed. The run task validates input hashes and all observation IDs before fitting."
        )
        return
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    config = manifest(args, cfg, fold_table)
    if manifest_path.exists():
        check(
            json.loads(manifest_path.read_text()) == config,
            "Settings, code or inputs changed. Choose a new --out.",
        )
    else:
        check(not any(out.iterdir()), "Choose an empty output folder")
        save_json(manifest_path, config)
    if (out / "COMPLETE").exists() and (out / "molfeat_summary.zip").exists():
        log("Already complete", out / "molfeat_summary.zip")
        return
    table.to_csv(out / "features.csv", index=False)
    settings = SimpleNamespace(
        merged=args.merged,
        fasta=args.fasta,
        radius=cfg["radius"],
        high=cfg["high"],
        low=cfg["low"],
    )
    log("Validating sites and rebuilding cohort")
    store = FeatureStore(settings, out)
    check(store.chem.index.equals(chem.index), "Compound order mismatch")
    d = observations(settings, store, out)
    folds, old = validate_reference(d, args.base, fold_table)
    # Preserve positions for raw predictions and reject stale caches even if original files change.
    state = cys_core.alignment_state(d, folds, blocks, store)
    check(
        state.hexdigest() == (args.base / "alignment.sha256").read_text().strip(),
        "Reference cohort, folds or features differ",
    )
    lock = out / "alignment.sha256"
    if lock.exists():
        check(
            lock.read_text() == state.hexdigest(),
            "Aligned input changed. Choose a fresh --out.",
        )
    else:
        check(not list(out.glob("fold*_*.json")), "Missing cache alignment hash")
        lock.write_text(state.hexdigest())
    log("Verified all archived IDs, labels and scaffold boundaries")
    stats = []
    parts = []
    times = []
    audits = []
    selected = ARMS
    for f, r in fold_table.iterrows():
        mask = folds == int(f)
        tr = d.loc[~mask]
        te = d.loc[mask]
        check(
            len(tr) == r.train and tr.y.sum() == r.train_hits and tr.y.nunique() == 2,
            "Training mismatch",
        )
        check(
            not te.duplicated(KEY + ["compound_id"]).any(),
            "Duplicate fragment in held-out group",
        )
        log("Fold", f, "train", len(tr), "test", len(te))
        prior = (
            tr.loc[tr.y.eq(1)].groupby("site_id", observed=True).compound_id.nunique()
        )
        pred = te[META + ["y"]].reset_index(drop=True)
        ids = out / f"ids_{f}.csv.gz"
        if not ids.exists():
            tmp = ids.with_suffix(".partial")
            te[[ID]].to_csv(
                tmp, index=False, compression={"method": "gzip", "compresslevel": 1}
            )
            tmp.replace(ids)
        studies = [
            ("ALL", slice(None)),
            *te.groupby("study_id", observed=True).indices.items(),
        ]
        store.mode = "window"
        for arm in selected:
            log(
                f"Fold {f} | {arm} | {len(times) + 1}/{len(selected) * len(fold_table)}"
            )
            p, info = checkpoint(
                out, f, arm, store, blocks[arm], tr, te, cfg["seed"], args.jobs
            )
            pred[arm] = p
            times.append(info)
            if arm == "ecfp4":
                gap = np.abs(old[mask] - p)
                audits.append(
                    dict(
                        fold=f,
                        rows=len(te),
                        hits=int(te.y.sum()),
                        max_abs_gap=float(gap.max()),
                        mean_abs_gap=float(gap.mean()),
                        matched_ids=True,
                        shared_scaffolds=0,
                    )
                )
                log("Max score difference vs archived full model", gap.max())
                if gap.max() > 1e-6:
                    log(
                        "WARNING: inspect baseline drift in fold_audit.csv. All new comparisons use refits."
                    )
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
            pd.DataFrame(audits).to_csv(out / "fold_audit.csv", index=False)
            gc.collect()
        del tr, te
        parts.append(evaluate(pred, f, prior))
        del pred
    del d, old
    log("Bootstrapping paired protein-level changes")
    tables = summaries(
        pd.concat([q[0] for q in parts], ignore_index=True),
        np.concatenate([q[1] for q in parts]),
        np.concatenate([q[2] for q in parts]),
        args.reps,
    )
    tables["metrics"] = pd.DataFrame(stats)
    tables["timing"] = pd.DataFrame(times)
    ap = tables["AP"].query("cohort=='ge1' and study=='ALL'")[["arm", "mean_AP"]]
    early = tables["topK"].query(
        "cohort=='ge1' and study=='ALL' and panel=='fixed25' and K==5"
    )
    tables["primary"] = early.merge(ap, on="arm", how="left").rename(
        columns={"mean_AP": "mixed_group_AP"}
    )
    for name, t in tables.items():
        t.to_csv(out / (name + ".csv"), index=False)
    (out / "methods.txt").write_text(NOTES, encoding="utf8")
    archive = out / "molfeat_summary.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name in [
            *(n + ".csv" for n in tables),
            "features.csv",
            "fold_audit.csv",
            "methods.txt",
            "manifest.json",
        ]:
            z.write(out / name, name)
    (out / "COMPLETE").write_text("Done")
    print(tables["primary"].round(6).to_string(index=False))
    log("Finished", archive)


if __name__ == "__main__":
    main(parameters())

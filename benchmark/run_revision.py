"""Run from Spyder with %run run_revision.py --task check. See README.md."""

import argparse
import gc
import importlib.metadata as md
import json
import os
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import revision_core as c
import revision_data as data
import revision_metrics as metrics
from revision_core import check, digest, log

# D = PhysChem16, warheads and context. Each site input is added to D.
MODES = {
    "D": "fragment",
    "DW": "window",
    "DWE": "window_esm",
    "ID": ("site_id", "context"),
}
ARCHIVE = {
    "D": "physchem16__fragment",
    "DW": "physchem16",
    "DWE": "physchem16__window_esm",
}


def seeds(x):
    items = [int(v) for v in x.split(",") if v]
    if (
        not items
        or len(set(items)) != len(items)
        or any(n <= 0 or n >= 2**31 - 1 or n == 314 for n in items)
    ):
        raise argparse.ArgumentTypeError("Use unique positive seeds other than 314")
    return items


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--task",
        choices=[
            "status",
            "check",
            "pilot",
            "controls",
            "measured",
            "main",
            "repeats",
            "all",
        ],
        default="status",
    )
    p.add_argument("--root", type=Path, default=Path("."))
    for k in ["merged", "fasta", "esm", "previous", "archive", "out"]:
        p.add_argument("--" + k, type=Path)
    p.add_argument("--jobs", default=8, type=int)
    p.add_argument("--shuffles", type=seeds, default="1701,1702,1703")
    p.add_argument("--split-seeds", type=seeds, default="101,202,303")
    p.add_argument("--model-seeds", type=seeds, default="701,702")
    p.add_argument(
        "--preview",
        action="store_true",
        help="Small smoke test only, uses separate outputs and 8 trees",
    )
    a = p.parse_args()
    project = a.root / "work"
    a.previous = a.previous or project / "molfeat_window_v1"
    a.archive = a.archive or project / "site_specificity_v1"
    a.merged = a.merged or project / "prepare/03_merged"
    a.fasta = (
        a.fasta
        or a.root / "inputs/human.fasta"
    )
    a.esm = a.esm or project / "sites_esm650.npz"
    a.out = a.out or project / "revision_runs_v1"
    a.k, a.trees, a.reps, a.radius = 5, 300, 1000, 10
    if a.preview:
        check(
            a.merged != project / "prepare/03_merged",
            "Use a small separate preview dataset",
        )
        a.out = a.out / "PREVIEW_ONLY"
        a.k, a.trees, a.reps = 3, 8, 40
    check(a.jobs >= 1, "--jobs must be positive")
    return a


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def save_json(path, record):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf8")
    os.replace(tmp, path)


def files(a):
    return [
        a.fasta,
        a.esm,
        *[
            a.merged / s
            for s in (
                "compounds.csv",
                "site_annotations.csv.gz",
                "ml_condition_training.csv.gz",
            )
        ],
    ]


def initialize(a):
    for p in files(a):
        check(p.is_file(), f"Missing {p}")
    versions = {
        p: md.version(p)
        for p in ["numpy", "pandas", "scipy", "scikit-learn", "rdkit", "lightgbm"]
    }
    log("Python", sys.executable, "packages", versions)
    log("Checking input hashes")
    hashes = [digest(p) for p in files(a)]
    if not a.preview:
        for p, h in zip(files(a), hashes):
            if p == a.esm:
                ok = h == data.EXPECTED["esm_sha256"]
            else:
                ok = h in data.EXPECTED["input_sha256"].values()
            check(
                ok,
                f"{p} differs from the archived manuscript input. Restore the original file.",
            )
        for k, v in versions.items():
            if v != data.EXPECTED["versions"][k]:
                log(
                    "Version differs from manuscript",
                    k,
                    "expected",
                    data.EXPECTED["versions"][k],
                )
    cfg = dict(
        files=hashes,
        versions=versions,
        trees=a.trees,
        k=a.k,
        preview=a.preview,
        model="LightGBM",
        jobs=a.jobs,
        shuffles=a.shuffles,
        split_seeds=a.split_seeds,
        model_seeds=a.model_seeds,
        code={
            x: digest(HERE / x)
            for x in [
                "revision_core.py",
                "revision_data.py",
                "revision_metrics.py",
                "run_revision.py",
                "expected.json",
                "expected_folds.csv",
            ]
        },
    )
    mp = a.out / "settings.json"
    if mp.exists():
        check(
            read_json(mp) == cfg,
            "Changed code, settings or inputs. Use the original settings or a fresh --out.",
        )
    else:
        check(
            not a.out.exists() or not any(a.out.iterdir()), "Use a fresh output folder"
        )
        a.out.mkdir(exist_ok=True, parents=True)
        save_json(mp, cfg)
    log("Output", a.out, "trees", a.trees, "jobs", a.jobs)


def archive_score(a, f, arm, n):
    if not a.reuse or arm not in ARCHIVE:
        return None
    name = ARCHIVE[arm]
    folder = a.previous if arm == "DW" else a.archive
    path = folder / f"fold{f}_{name}.npy"
    info = path.with_suffix(".json")
    if not (path.exists() and info.exists()):
        return None
    r = read_json(info)
    check(
        str(r["fold"]) == str(f) and r["arm"] == name and digest(path) == r["sha256"],
        f"Bad archive {path}",
    )
    if arm == "DW":
        check(
            r["sha256"] == data.EXPECTED["window_sources"][f]["physchem16_sha256"],
            "Window scores changed",
        )
    x = np.load(path, allow_pickle=False)
    check(x.shape == (n,) and np.isfinite(x).all(), "Bad archived scores")
    return x


def score(a, store, frag, tr, te, f, arm, folder, seed, measured, original):
    strict = te.strict.to_numpy()
    # Score domain is stored explicitly. A measured checkpoint can always supply strict scores.
    candidate = folder / f"f{f}_{arm}_measured.npy"
    need_all = measured or candidate.with_suffix(".json").exists()
    if not need_all:
        candidate = folder / f"f{f}_{arm}_strict.npy"
    n = len(te) if need_all else int(strict.sum())
    meta = candidate.with_suffix(".json")
    if meta.is_file():
        r = read_json(meta)
        check(
            candidate.exists()
            and digest(candidate) == r["sha256"]
            and r["model_seed"] == seed
            and r["arm"] == arm
            and r["fold"] == f,
            "Bad checkpoint " + str(candidate),
        )
        pred = np.load(candidate, allow_pickle=False)
        log("Reusing", candidate.name)
    else:
        old = archive_score(a, f, arm, int(strict.sum())) if original else None
        start = time.monotonic()
        err = None
        if old is not None and not need_all:
            pred = old
            source = "archived"
        else:
            log(
                "Fitting",
                folder.name,
                "fold",
                f,
                arm,
                "model seed",
                seed,
                "train",
                len(tr),
                "test",
                n,
            )
            store.mode = MODES.get(arm, ("shuffle_w", "context", "shuffle_e"))
            if arm.startswith("shuffle_"):
                perm = data.permutation(len(store.sites), int(arm.split("_")[1]))
                store.blocks["shuffle_w"] = store.blocks["window"][perm]
                store.blocks["shuffle_e"] = store.blocks["esm"][perm]
            pred = c.predict(
                store, frag, tr, te if need_all else te.loc[strict], seed, a.jobs
            )
            source = "refit"
            if old is not None:
                err = float(np.max(np.abs(pred[strict] - old)))
                log("Max difference from archived strict scores", err)
                check(
                    err < 1e-6,
                    "Refit differs from the archived score array. Check the original software versions.",
                )
        check(pred.shape == (n,) and np.isfinite(pred).all(), "Invalid predictions")
        tmp = candidate.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.save(stream, pred, allow_pickle=False)
        tmp.replace(candidate)
        save_json(
            meta,
            dict(
                fold=f,
                arm=arm,
                model_seed=seed,
                domain="measured" if need_all else "strict",
                source=source,
                max_difference=err,
                seconds=round(time.monotonic() - start, 2),
                sha256=digest(candidate),
            ),
        )
        log("Saved", candidate.name, "source", source)
    check(
        pred.shape == (n,)
        and np.isfinite(pred).all()
        and pred.min() >= 0
        and pred.max() <= 1,
        "Invalid scores",
    )
    if need_all:
        return pred
    out = np.full(len(te), np.nan)
    out[strict] = pred
    return out


def save_report(a, label, tables, subfolders):
    target = a.out / label
    target.mkdir(exist_ok=True)
    for name, t in tables.items():
        t.to_csv(target / (name + ".csv"), index=False, float_format="%.10g")
    dest = a.out / (label + "_summary.zip")
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in tables:
            z.write(target / (name + ".csv"), name + ".csv")
        for n in ["settings.json", "cohort.csv", "row_order.json"]:
            z.write(a.out / n, n)
        for sub in subfolders:
            for item in ["partition.json", "split_audit.csv", "compound_folds.csv"]:
                z.write(sub / item, sub.name + "/" + item)
            for item in sub.glob("f*.json"):
                z.write(item, sub.name + "/" + item.name)
    tmp.replace(dest)
    (target / "COMPLETE").write_text("Complete for " + label + " only")
    log("Report", dest)
    b = tables["paired"]
    if len(b):
        print(
            b.query(
                "study=='ALL' and prior=='all' and candidate=='DWE' and baseline!='random'"
            )[
                [
                    k
                    for k in [
                        "run",
                        "panel",
                        "groups",
                        "baseline",
                        "candidate",
                        "delta_pp",
                        "low_pp",
                        "high_pp",
                    ]
                    if k in b
                ]
            ]
            .round(5)
            .to_string(index=False),
            flush=True,
        )


def experiment(a, store, frag, d, fold, folder, seed, original, label):
    controls = label in ("pilot", "main", "controls")
    measured = label in ("pilot", "main", "measured")
    arms = ["D", "DWE"]
    if controls:
        arms += ["DW", "ID", *["shuffle_" + str(s) for s in a.shuffles]]
    panels = {k: [] for k in (["I", "II", "III"] if measured else ["I"])}
    rev = []
    for f in range(1 if label == "pilot" else a.k):
        mask = fold == f
        tr = d.loc[
            (~mask) & d.strict.to_numpy(),
            ["site_row", "chem_row", *c.CATS, *c.NUM, "y"],
        ]
        check(tr.y.nunique() == 2, "Training needs both classes")
        prior = (
            d.loc[(~mask) & (d.y.to_numpy() == 1), ["site_id", "compound_id"]]
            .groupby("site_id", observed=True)
            .compound_id.nunique()
        )
        te = d.loc[mask].reset_index(drop=True)
        log(label, folder.name, "fold", f, "prior-supported sites", len(prior))
        scores = {}
        for u in arms:
            scores[u] = score(
                a,
                store,
                frag,
                tr,
                te,
                f,
                u,
                folder,
                seed,
                measured and u in ("D", "DWE"),
                original,
            )
            gc.collect()
        del tr
        for key, parts in panels.items():
            used = scores if key == "I" else {u: scores[u] for u in ("D", "DWE")}
            t, r = metrics.panel(te, prior, used, f, key)
            if key == "I":
                if original and not a.preview:
                    metrics.verify(t, r, f)
                rev.append(r)
            elif key == "II":
                b = panels["I"][-1]
                check(
                    len(b) == len(t) and b.hits.sum() == t.hits.sum(),
                    "Panel II changed the fixed groups",
                )
            parts.append(t)
            log("Panel", key, "groups", len(t), "strict hits", int(t.hits.sum()))
        del te, scores, used
        gc.collect()
    pool = {k: pd.concat(v, ignore_index=True) for k, v in panels.items()}
    rv = pd.concat(rev, ignore_index=True)
    if "II" in pool:
        key = c.KEY + ["fold"]
        keys = lambda t: set(map(tuple, t[key].to_numpy()))
        check(
            keys(pool["I"]) == keys(pool["II"])
            and keys(pool["II"]) <= keys(pool["III"]),
            "Eligibility mismatch",
        )
    results = {}
    for key, t in pool.items():
        used = arms if key == "I" else ["D", "DWE"]
        report = metrics.summarize(
            {key: t}, rv if key == "I" else rv.iloc[:0], used, a.reps
        )
        for n, z in report.items():
            if n == "reversals" and key != "I":
                continue
            results.setdefault(n, []).append(z)
    if "II" in pool:
        results["displacement"] = [metrics.displacement(pool["I"], pool["II"], a.reps)]
    return {name: pd.concat(x, ignore_index=True) for name, x in results.items()}


def run(a):
    if a.task == "status":
        for p in files(a) + [a.previous, a.archive]:
            print("Found" if p.exists() else "Missing", p)
        print("Checkpoint files", len(list(a.out.glob("fits/*/f*.json"))))
        for p in a.out.glob("*_summary.zip"):
            print(p)
        return
    import hashlib

    initialize(a)
    store, frag = data.features(a)
    d = data.read_measured(a, store)
    base = data.baseline(d, a)
    # Reuse a score array only when the test membership and ordered cohort match.
    state = hashlib.sha256(base.tobytes())
    for i in range(0, len(d), 300000):
        state.update(
            pd.util.hash_pandas_object(
                d.observation_id.iloc[i : i + 300000], index=False
            )
            .to_numpy()
            .tobytes()
        )
    order = a.out / "row_order.json"
    now = {"row_order_sha256": state.hexdigest()}
    if order.exists():
        check(read_json(order) == now, "Changed row order or baseline folds")
    else:
        save_json(order, now)
    d.drop(columns=["observation_id"], inplace=True)
    gc.collect()
    jobs = [("reference", 314, 314)]
    if a.task in ["check", "all", "repeats"]:
        jobs.extend((f"split_{s}", s, 314) for s in a.split_seeds)
        jobs.extend((f"model_{s}", 314, s) for s in a.model_seeds)
    unique = set()
    folders = []
    collected = {}
    for tag, splitseed, seed in jobs:
        original = tag == "reference"
        folder = a.out / "fits" / tag
        folder.mkdir(parents=True, exist_ok=True)
        folders.append(folder)
        fold = base if splitseed == 314 else data.partition(d, a.k, splitseed, False)
        signature = data.audit(d, fold, base, a.k, folder)
        foldhash = folder / "partition.json"
        saved = {"partition_sha256": hashlib.sha256(fold.tobytes()).hexdigest()}
        if foldhash.exists():
            check(read_json(foldhash) == saved, "Partition changed")
        else:
            save_json(foldhash, saved)
        if seed == 314:
            check(
                signature not in unique,
                "Equivalent partitions detected. Choose distinct split seeds and a fresh output directory.",
            )
            unique.add(signature)
        if a.task == "check":
            if original:
                for f in range(a.k):
                    n = int(((base == f) & d.strict.to_numpy()).sum())
                    present = [
                        u for u in ARCHIVE if archive_score(a, f, u, n) is not None
                    ]
                    log("Fold", f, "available scores", present)
            continue
        if original and a.task != "repeats":
            label = "main" if a.task == "all" else a.task
            tables = experiment(a, store, frag, d, fold, folder, seed, True, label)
            save_report(a, label, tables, [folder])
            if a.task != "all":
                return
        # Same two arms, same labeled panel for every sensitivity run.
        tables = experiment(a, store, frag, d, fold, folder, seed, original, "repeats")
        for key, t in tables.items():
            collected.setdefault(key, []).append(
                t.assign(run=tag, split_seed=splitseed, model_seed=seed)
            )
    if a.task == "check":
        log("Cohort and partition checks passed. No model fitting.")
        return
    report = {k: pd.concat(v, ignore_index=True) for k, v in collected.items()}
    b = report["paired"].query("baseline=='D' and candidate=='DWE'").copy()
    spread = []
    for kind in ["split", "model"]:
        t = b[b.run.str.startswith(kind + "_")]
        for (study, prior), g in t.groupby(["study", "prior"]):
            spread.append(
                dict(
                    variation=kind,
                    study=study,
                    prior=prior,
                    runs=len(g),
                    positive=int((g.delta_pp > 0).sum()),
                    min_pp=g.delta_pp.min(),
                    mean_pp=g.delta_pp.mean(),
                    max_pp=g.delta_pp.max(),
                    sd_pp=g.delta_pp.std(),
                    reference_pp=b.loc[
                        (b.run == "reference")
                        & (b.study == study)
                        & (b.prior == prior),
                        "delta_pp",
                    ].mean(),
                )
            )
    report["repeat_spread"] = pd.DataFrame(spread)
    save_report(a, "repeats", report, folders)


if __name__ == "__main__":
    run(arguments())

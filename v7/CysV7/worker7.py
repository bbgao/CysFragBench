"""Rebuild both thresholds from raw CR in one pass. Score the identical eligible panel."""

import argparse, gc, hashlib, importlib.metadata as md, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import revision_core as c
import revision_data as data
from revision_core import log, check, digest
import report7 as report

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, obj):
    tmp = p.with_suffix(".partjson")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf8")
    tmp.replace(p)


def args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--task",
        choices=[
            "check",
            "pilot",
            "all",
            "measured",
            "shuffle",
            "threshold",
            "warhead",
            "series",
            "summarize",
            "selftest",
            "status",
        ],
        default="status",
    )
    p.add_argument("--root", type=Path, default=Path("D:/cysteine"))
    for name in ["merged", "fasta", "esm", "runs", "out"]:
        p.add_argument("--" + name, type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--no-reuse", action="store_true")
    a = p.parse_args(argv)
    if a.jobs < 1 or not 1 <= a.repeats <= 100 or a.reps < 100:
        p.error("jobs >=1, repeats 1..100, reps >=100")
    project = a.root / "CysInteraction_AF"
    a.out = a.out or project / "review_v7"
    a.runs = a.runs or project / "revision_runs_v1"
    a.merged = a.merged or a.root / "ML_merged_v1/03_merged"
    a.fasta = a.fasta or a.root / "reference" / next(
        n for n in data.EXPECTED["input_sha256"] if n.endswith(".fasta")
    )
    a.esm = a.esm or project / "sites_esm650.npz"
    a.preview = False
    a.radius = 10
    a.trees = 300
    a.registry = HERE / "folds.csv"
    return a


def inputs(a):
    return [
        a.fasta,
        a.esm,
        *[
            a.merged / n
            for n in [
                "compounds.csv",
                "site_annotations.csv.gz",
                "ml_condition_training.csv.gz",
            ]
        ],
    ]


def init(a):
    hashes = []
    for path in inputs(a):
        check(path.is_file(), f"Missing {path}")
        log("Verifying", path)
        h = digest(path)
        hashes.append(h)
        expected = data.EXPECTED
        if not a.preview:
            target = (
                expected["esm_sha256"]
                if path == a.esm
                else expected["input_sha256"][
                    (
                        next(
                            n for n in expected["input_sha256"] if n.endswith(".fasta")
                        )
                        if path == a.fasta
                        else path.name
                    )
                ]
            )
            check(
                h == target,
                f"Original input checksum mismatch for {path}. Restore the manuscript input.",
            )
    versions = {
        k: md.version(k)
        for k in ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "rdkit"]
    }
    log("Interpreter", sys.executable, versions)
    cfg = dict(
        files=hashes,
        versions=versions,
        trees=a.trees,
        jobs=a.jobs,
        preview=a.preview,
        registry=digest(a.registry),
        source={
            n: digest(HERE / n)
            for n in [
                "worker7.py",
                "report7.py",
                "repair_threshold_v7.py",
                "anchors.csv",
                "revision_data.py",
                "revision_core.py",
                "cr2_audit.py",
                "expected.json",
                "expected_folds.csv",
            ]
        },
    )
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / "settings.json"
    if p.exists():
        check(
            read(p) == cfg,
            "Input, code, jobs or environment changed. Use the original setup or choose a new --out.",
        )
    else:
        check(not any(a.out.iterdir()), "Use a fresh --out directory")
        save(p, cfg)
    a.config = cfg
    log("Output", a.out, "threads", a.jobs)
    for name in ["cache", "reports", "local"]:
        (a.out / name).mkdir(exist_ok=True)


def shuffle_map(store, tr, seed):
    pairs = tr[["site_row", "study_id"]].drop_duplicates().copy()
    pairs["study_id"] = pairs.study_id.astype(str)
    signature = pairs.groupby("site_row", observed=True).study_id.agg(
        lambda x: "|".join(sorted(x))
    )
    hits = tr.loc[tr.y.eq(1)].groupby("site_row", observed=True).chem_row.nunique()
    idx = np.arange(len(store.sites))
    strata = pd.DataFrame(
        dict(
            studies=signature.reindex(idx, fill_value=""),
            tier=np.digitize(hits.reindex(idx, fill_value=0), [1, 2, 5]),
        )
    )
    rng = np.random.default_rng(seed)
    perm = idx.copy()
    single = np.zeros(len(idx), bool)
    for ids in strata.groupby(["studies", "tier"]).indices.values():
        if len(ids) == 1:
            single[ids] = True
            continue
        x = rng.permutation(ids)
        while np.any(x == ids):
            x = rng.permutation(ids)
        perm[ids] = x
    check(
        np.array_equal(np.sort(perm), idx) and np.array_equal(single, perm == idx),
        "Invalid assignment",
    )
    code = single.astype("uint8")
    for old, new, bit in [("window", "sw", 2), ("esm", "se", 4)]:
        orig = store.blocks[old]
        store.blocks[new] = orig[perm]
        changed = (orig != store.blocks[new]).getnnz(axis=1) > 0
        code[changed] |= bit
    return perm, code


def reconstruct(a):
    store, frag = data.features(a)
    d = data.read_measured(a, store)
    reg = (
        pd.read_csv(a.registry)
        .set_index("compound_id", verify_integrity=True)
        .loc[store.chem.index]
    )
    check(
        reg.groupby("scaffold").reference.nunique().max() == 1
        and reg.groupby(store.chem.scaffold).scaffold.nunique().max() == 1
        and store.chem.scaffold.groupby(reg.scaffold).nunique().max() == 1,
        "Series grouping mismatch",
    )
    check(
        set(reg.reference) == set(range(5))
        and reg.groupby(store.chem.scaffold).reference.nunique().max() == 1,
        "Scaffold leakage",
    )
    fold = reg.reference.to_numpy(np.int16)[d.chem_row.to_numpy()]
    raw = hashlib.sha256(fold.tobytes())
    sig = raw.copy()
    for i in range(0, len(d), 300000):
        sig.update(
            pd.util.hash_pandas_object(
                d.observation_id.iloc[i : i + 300000], index=False
            )
            .to_numpy()
            .tobytes()
        )
    if not a.preview:
        for f, r in data.TARGET.iterrows():
            m = (fold == f) & d.strict.to_numpy()
            check(
                m.sum() == r.n and d.y.to_numpy()[m].sum() == r.hits,
                "Reference fold counts changed",
            )
    a.reuse = False
    root = a.runs
    try:
        cfg = read(root / "settings.json")
        a.reuse = (
            not a.no_reuse
            and cfg["files"] == a.config["files"]
            and not cfg["preview"]
            and cfg["trees"] == 300
            and cfg["k"] == 5
            and all(cfg["versions"][k] == v for k, v in a.config["versions"].items())
            and read(root / "row_order.json")["row_order_sha256"] == sig.hexdigest()
            and read(root / "fits/reference/partition.json")["partition_sha256"]
            == raw.hexdigest()
        )
    except (OSError, KeyError, ValueError):
        pass
    log("Legacy measured score reuse eligible:", a.reuse)
    d.drop(columns=["observation_id", "compound_id", "scaffold"], inplace=True)
    flags = store.chem[["chloroacetamide", "acrylamide_family"]].copy()
    flags["series"] = reg.scaffold
    flags["fold"] = reg.reference
    flags.to_csv(a.out / "local/chemistry.csv")
    return store, frag, d, fold, flags


def legacy(a, f, arm, n):
    if not a.reuse or arm not in ("D", "DWE", "DW"):
        return None
    p = a.runs / "fits/reference" / f"f{f}_{arm}_measured.npy"
    if not (p.exists() and p.with_suffix(".json").exists()):
        return None
    r = read(p.with_suffix(".json"))
    check(
        (r["arm"], r["fold"], r["model_seed"], r["domain"]) == (arm, f, 314, "measured")
        and digest(p) == r["sha256"],
        f"Bad archive {p}. Restore or use --no-reuse in a new output.",
    )
    x = np.load(p, allow_pickle=False)
    check(
        x.shape == (n,) and np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1,
        "Invalid measured predictions",
    )
    return x


def panel(d, fold, f, chem):
    outside = (fold != f) & d.y.eq(1).to_numpy()
    prior = d.loc[outside].groupby("site_row", observed=True).chem_row.nunique()
    test = d.loc[fold == f].reset_index(drop=True)
    b = test.loc[test.site_row.isin(prior.index)].copy()
    b = b.loc[b.groupby(c.KEY, observed=True).y.transform("size") >= 25].copy()
    ix = b.index.to_numpy()
    b["prior"] = b.site_row.map(prior)
    b["fold"] = f
    for k in ["series", "chloroacetamide", "acrylamide_family"]:
        b[k] = chem[k].to_numpy()[b.chem_row]
    for k in ["site_id", "study_id", "condition_id", "protein"]:
        b[k] = b[k].astype(str)
    check(
        len(b) > 0 and (b.prior > 0).all() and (b.y <= b.hit2).all(),
        "Bad evaluation cohort",
    )
    return b.reset_index(drop=True), ix, len(test)


def training(d, fold, f, broad):
    cols = ["site_row", "chem_row", "study_id", *c.CATS, *c.NUM]
    label, ok = ("hit2", "train2") if broad else ("y", "strict")
    t = d.loc[(fold != f) & d[ok].to_numpy(), cols + [label]].rename(
        columns={label: "y"}
    )
    check(t.y.nunique() == 2, "Training needs both labels")
    return t


def path(a, f, name):
    return a.out / "cache" / f"f{f}_{name}.npz"


def panelpath(a, f):
    return a.out / "cache" / f"f{f}_panel.csv.gz"


def valid(p):
    m = p.with_suffix(".json")
    if not m.exists():
        return False
    check(
        p.exists() and digest(p) == read(m)["sha"],
        f"Damaged checkpoint {p}. Restore or choose a fresh --out.",
    )
    return True


def runfits(a, arms, fs):
    if a.task != "check" and all(
        valid(panelpath(a, f)) and all(valid(path(a, f, u)) for u in arms) for f in fs
    ):
        log("All requested predictions cached")
        return
    store, frag, d, fold, chem = reconstruct(a)
    for f in fs:
        te, ix, n = panel(d, fold, f, chem)
        log(
            "Fold",
            f,
            "eligible candidates",
            len(te),
            "groups",
            len(te.drop_duplicates(c.KEY)),
        )
        sig = hashlib.sha256(
            pd.util.hash_pandas_object(te, index=False).values.tobytes()
        ).hexdigest()
        p = panelpath(a, f)
        if valid(p):
            check(read(p.with_suffix(".json"))["order"] == sig, "Panel changed")
        else:
            tmp = p.with_suffix(".part")
            te[
                [
                    "fold",
                    *c.KEY,
                    "protein",
                    "site_row",
                    "chem_row",
                    "series",
                    "chloroacetamide",
                    "acrylamide_family",
                    "prior",
                    "strict",
                    "y",
                    "hit2",
                ]
            ].to_csv(
                tmp, index=False, compression={"method": "gzip", "compresslevel": 1}
            )
            tmp.replace(p)
            save(p.with_suffix(".json"), dict(order=sig, sha=digest(p)))
        if a.task == "check":
            for u in ["D", "DW", "DWE"]:
                log(
                    "Legacy",
                    u,
                    "available" if legacy(a, f, u, n) is not None else "unavailable",
                )
            continue
        for broad in [False, True]:
            tr = None
            for u in arms:
                if u.startswith("B_") != broad:
                    continue
                p = path(a, f, u)
                if valid(p):
                    check(
                        read(p.with_suffix(".json"))["order"] == sig,
                        "Cache order changed",
                    )
                    log("Reusing fold", f, u)
                    continue
                log("Starting fold", f, u, "arm", arms.index(u) + 1, "of", len(arms))
                old = legacy(a, f, u, n)
                payload = {}
                source = "fit"
                if old is not None:
                    scores = old[ix]
                    source = "archived_measured"
                    log("Validated prior score array", u, f)
                else:
                    if tr is None:
                        tr = training(d, fold, f, broad)
                    mode = u.removeprefix("B_")
                    if u.startswith("S_"):
                        mode = "SHUFFLE"
                        seed = int(u[2:]) + f
                        perm, code = shuffle_map(store, tr, seed)
                        payload.update(
                            change=code[te.site_row.to_numpy()],
                            assigned=perm[te.site_row.to_numpy()].astype("int32"),
                        )
                    scores = c.fit(store, frag, tr, te, mode, a.jobs)
                check(
                    scores.shape == (len(te),)
                    and np.isfinite(scores).all()
                    and scores.min() >= 0
                    and scores.max() <= 1,
                    "Invalid prediction vector",
                )
                tmp = p.with_suffix(".part")
                with tmp.open("wb") as handle:
                    np.savez(handle, score=scores, **payload)
                tmp.replace(p)
                save(
                    p.with_suffix(".json"),
                    dict(sha=digest(p), order=sig, source=source, arm=u, fold=f),
                )
                log("Checkpoint", p.name, source)
                del scores, old, payload
                gc.collect()
            del tr
            gc.collect()


def run(a):
    if a.task == "selftest":
        from test_v7 import tests

        return tests()
    if a.task == "status":
        for p in inputs(a) + [a.runs]:
            log("Found" if p.exists() else "Missing", p)
        log("Saved score files", len(list((a.out / "cache").glob("*.npz"))))
        return
    tasks = ["measured", "threshold", "warhead", "series", "shuffle"]
    if a.task == "summarize":
        return report.bundle(a.out)
    init(a)
    if a.task == "check":
        runfits(a, [], range(5))
        report.verify_panels(a)
        log("Check passed. No model fitting.")
        return
    # Deliver the cheaper paired analyses before the long permutation runs.
    selected = tasks if a.task == "all" else [a.task]
    for task in selected:
        log("Task", task)
        arms = ["D", "DWE"]
        if task in ["measured", "pilot"]:
            arms += ["DW", "DE", "CAT"]
        if task == "threshold":
            arms += ["B_D", "B_DWE"]
        if task == "shuffle":
            arms += ["S_" + str(1701 + i * 100) for i in range(a.repeats)]
        fs = range(1 if task == "pilot" else 5)
        runfits(a, arms, fs)
        gc.collect()
        report.analyze(a, task, arms, fs)
        report.bundle(a.out)


if __name__ == "__main__":
    run(args())

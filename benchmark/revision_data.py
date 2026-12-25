"""Reconstruct the measured cohort. The strict subset alone controls fitting and prior hits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import revision_core as c
from revision_core import check, log
from scipy import sparse
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
EXPECTED = json.loads((HERE / "expected.json").read_text())
TARGET = pd.read_csv(HERE / "expected_folds.csv").set_index("fold")


def permutation(n, seed):
    # A bijection with no site receiving its own vector. Same mapping for W and E.
    check(n > 1, "Too few sites")
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all():
            return p


def features(a):
    store = c.FeatureStore(a, a.out)
    store.trees = a.trees
    c.load_sites(store, a)
    frag = c.physchem(store, a.merged)
    n = len(store.sites)
    store.blocks["site_id"] = sparse.eye(n, dtype=np.float32, format="csr")
    log("Registered compounds", len(store.chem), "validated site index", n)
    return store, frag


def read_measured(a, store):
    parts = []
    tally = []
    from cr2_audit import summarize, verify
    audit_tables = []
    relax = getattr(a, "high", 4) == 2
    for j, b in enumerate(
        pd.read_csv(
            a.merged / "ml_condition_training.csv.gz",
            usecols=c.KEYS + ["competition_ratio"],
            chunksize=200000,
            keep_default_na=False,
        )
    ):
        if j % 10 == 0:
            log("Input rows processed", j * 200000)
        cr = pd.to_numeric(b.pop("competition_ratio"), errors="raise")
        check((np.isfinite(cr) & cr.gt(0)).all(), "Invalid measured ratio")
        b["strict"] = cr.le(1.2) | cr.ge(getattr(a, "high", 4))
        # Binary event indicator for observed hit recovery. Intermediate rows never train.
        b["y"] = cr.ge(getattr(a, "high", 4)).astype(np.uint8)
        if relax:
            b["raw_ratio"] = cr
        b = b.merge(
            store.good.assign(ok=True),
            on=["condition_id", "site_id"],
            validate="many_to_one",
            how="left",
            sort=False,
        )
        b["valid"] = b.ok.eq(True)
        if relax:
            audit_tables.append(summarize(b))
        b["retained"] = b.valid & b.strict
        tally.append(
            b.groupby("study_id").agg(
                input_rows=("y", "size"),
                measured=("valid", "sum"),
                strict=("strict", "sum"),
                retained=("retained", "sum"),
            )
        )
        v = b.loc[b.valid, c.KEYS + ["strict", "y"]].copy()
        for col in c.KEYS:
            if col not in c.NUM + ["observation_id"]:
                v[col] = v[col].astype("category")
        parts.append(v)
    counts = pd.concat(tally).groupby(level=0).sum()
    counts.to_csv(a.out / "cohort.csv")
    if relax:
        verify(audit_tables, a.out)
    # Normalize categories before concatenating chunk-local dictionaries.
    for k in [*c.KEY, "compound_id", *c.CATS]:
        levels = pd.Index(
            sorted(set().union(*(set(b[k].cat.categories) for b in parts)))
        )
        for b in parts:
            b[k] = b[k].cat.set_categories(levels)
    d = pd.concat(parts, ignore_index=True)
    del parts
    check(
        len(d) > 0 and d.observation_id.is_unique,
        "Missing or duplicated observation IDs",
    )
    check(
        not d.duplicated(c.KEY + ["compound_id"]).any(),
        "Duplicate group-compound measurement",
    )
    check(
        (
            d.groupby(["study_id", "condition_id"], observed=True)[
                c.CATS + c.NUM
            ].nunique(dropna=False)
            <= 1
        )
        .all()
        .all(),
        "Variable context inside assay",
    )
    check(not d[c.CATS + c.NUM].isna().any().any(), "Missing assay context")
    d["site_row"] = store.sites.index.get_indexer(d.site_id).astype(np.int32)
    d["chem_row"] = store.chem.index.get_indexer(d.compound_id).astype(np.int32)
    check(d.site_row.min() >= 0 and d.chem_row.min() >= 0, "Unmapped compound or site")
    proteins = store.sites.accession.str.replace(r"-\d+$", "", regex=True)
    d["protein"] = pd.Categorical(proteins.to_numpy()[d.site_row.to_numpy()])
    d["scaffold"] = pd.Categorical(
        store.chem.scaffold.to_numpy()[d.chem_row.to_numpy()]
    )
    if not a.preview and getattr(a, "high", 4) == 4:
        check(
            counts.input_rows.sum() == 35756531
            and d.strict.sum() == 28613318
            and d.y.sum() == 21457,
            "Cohort differs from the manuscript",
        )
    log(
        "Validated measurements",
        len(d),
        "strict",
        d.strict.sum(),
        "intermediate",
        (~d.strict).sum(),
    )
    return d


def assign(counts, k, seed, original):
    # Original code only shuffled equal sizes. Repeats randomize blocks of
    # similarly sized scaffolds, then greedily balance strict observation counts.
    check(len(counts) >= k, "Too few scaffolds")
    rng = np.random.default_rng(seed)
    if original:
        order = counts.iloc[rng.permutation(len(counts))].sort_values(
            ascending=False, kind="stable"
        )
    else:
        v = counts.sort_index().sort_values(ascending=False, kind="stable")
        width = 2 * k
        order = v.iloc[
            np.concatenate(
                [
                    rng.permutation(np.arange(i, min(i + width, len(v))))
                    for i in range(0, len(v), width)
                ]
            )
        ]
    size = np.zeros(k, dtype=np.int64)
    mapping = {}
    for key, n in order.items():
        j = int(np.argmin(size))
        mapping[key] = j
        size[j] += n
    return mapping


def partition(d, k, seed, original):
    strict = d.loc[d.strict, "scaffold"].cat.remove_unused_categories()
    counts = strict.value_counts()
    mp = assign(counts, k, seed, original)
    # Keep the original labeled fold assignments even if an intermediate-only
    # scaffold exists. Such scaffolds have no labeled training observations.
    unseen = sorted(set(d.scaffold.cat.categories) - set(mp))
    rng = np.random.default_rng(seed + 8041)
    for key in unseen:
        mp[key] = int(rng.integers(k))
    return d.scaffold.map(mp).to_numpy(dtype=np.int16)


def baseline(d, a):
    fold = partition(d, a.k, 314, True)
    a.reuse = False
    if a.preview:
        return fold
    ids = [a.previous / f"ids_{f}.csv.gz" for f in range(a.k)]
    if all(x.is_file() for x in ids):
        # Authoritative archived ID order is required for reuse of naked numpy arrays.
        log("Checking exact observation order in all five archived folds")
        idx = pd.Index(d.observation_id)
        old = np.full(len(d), -1, np.int16)
        for f, path in enumerate(ids):
            obs = pd.read_csv(
                path, usecols=["observation_id"], dtype=str, keep_default_na=False
            ).observation_id
            ix = idx.get_indexer(obs)
            check(
                len(ix) == TARGET.at[f, "n"]
                and ix.min() >= 0
                and np.all(ix[1:] > ix[:-1])
                and (old[ix] == -1).all(),
                f"Missing, duplicated, or out-of-order IDs in {path}",
            )
            old[ix] = f
            log("Verified fold", f, len(ix))
        check(
            np.array_equal(old >= 0, d.strict.to_numpy()), "Strict observations changed"
        )
        if not np.array_equal(old[d.strict], fold[d.strict]):
            log("Using archived membership instead of reconstructed order")
            pairs = (
                pd.DataFrame({"s": d.scaffold, "f": old})
                .loc[d.strict]
                .drop_duplicates()
            )
            check(pairs.s.is_unique, "Original scaffold leakage")
            mp = dict(zip(pairs.s, pairs.f))
            fold = np.array(
                [mp.get(v, fold[i]) for i, v in enumerate(d.scaffold)], np.int16
            )
        source = a.archive / "manifest.json"
        if source.exists() and (a.previous / "alignment.sha256").exists():
            m = json.loads(source.read_text(encoding="utf8"))
            a.reuse = (
                m.get("alignment")
                == EXPECTED["alignment"]
                == (a.previous / "alignment.sha256").read_text().strip()
                and m.get("esm_sha256") == EXPECTED["esm_sha256"]
                and (a.archive / "COMPLETE").exists()
            )
    for f, r in TARGET.iterrows():
        take = (fold == f) & d.strict.to_numpy()
        check(
            take.sum() == r.n and d.y.to_numpy()[take].sum() == r.hits,
            "Original split mismatch. Restore molfeat_window_v1/ids_*.csv.gz",
        )
    log("Archived score reuse eligible:", a.reuse, "(otherwise refit)")
    return fold


def audit(d, fold, base, k, where):
    check(set(np.unique(fold)) == set(range(k)), "Missing or incorrect fold")
    tab = d[["compound_id", "scaffold"]].drop_duplicates().copy()
    tab["fold"] = fold[tab.index]
    check(
        tab.compound_id.is_unique
        and tab.groupby("scaffold", observed=True).fold.nunique().max() == 1,
        "Scaffold leakage",
    )
    tab.sort_values("compound_id").to_csv(where / "compound_folds.csv", index=False)

    def agreement(x, y):
        cm = np.bincount(x.astype("int32") * k + y, minlength=k * k).reshape(k, k)
        r, s = linear_sum_assignment(-cm)
        return float(cm[r, s].sum() / cm.sum())

    idx = tab.drop_duplicates("scaffold").index
    sim = agreement(base[idx], fold[idx])
    labeled = d.strict.to_numpy()
    row_sim = agreement(base[labeled], fold[labeled])
    log(
        "Best relabeled overlap with original, scaffolds",
        round(sim, 4),
        "strict rows",
        round(row_sim, 4),
    )
    rec = []
    for f in range(k):
        test = fold == f
        t = test & labeled
        rec.append(
            dict(
                fold=f,
                measured=int(test.sum()),
                strict=int(t.sum()),
                hits=int(d.y.to_numpy()[t].sum()),
                compounds=int(tab.fold.eq(f).sum()),
                scaffolds=int(tab.loc[tab.fold.eq(f), "scaffold"].nunique()),
                shared_scaffolds=0,
                scaffold_overlap_original=sim,
                strict_row_overlap_original=row_sim,
            )
        )
    pd.DataFrame(rec).to_csv(where / "split_audit.csv", index=False)
    keys = tab.drop_duplicates("scaffold").sort_values("scaffold").fold.to_numpy()
    return tuple(
        tuple(np.flatnonzero(keys == i))
        for i in sorted(range(k), key=lambda j: np.flatnonzero(keys == j)[0])
    )

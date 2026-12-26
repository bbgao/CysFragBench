"""Reconstruct the measured cohort. CR4 defines prior evidence in all analyses."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import revision_core as c
from revision_core import check, log

HERE = Path(__file__).resolve().parent
EXPECTED = json.loads((HERE / "expected.json").read_text())
TARGET = pd.read_csv(HERE / "expected_folds.csv").set_index("fold")


def features(a):
    store = c.FeatureStore(a, a.out)
    store.trees = a.trees
    c.load_sites(store, a)
    frag = c.physchem(store, a.merged)
    n = len(store.sites)

    log("Registered compounds", len(store.chem), "validated site index", n)
    return store, frag


def read_measured(a, store):
    parts = []
    tally = []
    from cr2_audit import summarize, verify

    audit_tables = []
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
        b["strict"] = cr.le(1.2) | cr.ge(4)
        # Binary event indicator for observed hit recovery. Only threshold-specific high and low rows train.
        b["y"] = cr.ge(4).astype(np.uint8)
        b["raw_ratio"] = cr
        b["hit2"] = cr.ge(2).astype(np.uint8)
        b["train2"] = cr.le(1.2) | cr.ge(2)
        b = b.merge(
            store.good.assign(ok=True),
            on=["condition_id", "site_id"],
            validate="many_to_one",
            how="left",
            sort=False,
        )
        b["valid"] = b.ok.eq(True)
        audit_tables.append(summarize(b.assign(y=b.hit2, strict=b.train2)))
        b["retained"] = b.valid & b.strict
        tally.append(
            b.groupby("study_id").agg(
                input_rows=("y", "size"),
                measured=("valid", "sum"),
                strict=("strict", "sum"),
                retained=("retained", "sum"),
            )
        )
        v = b.loc[b.valid, c.KEYS + ["strict", "y", "hit2", "train2"]].copy()
        for col in c.KEYS:
            if col not in c.NUM + ["observation_id"]:
                v[col] = v[col].astype("category")
        parts.append(v)
    counts = pd.concat(tally).groupby(level=0).sum()
    counts.to_csv(a.out / "cohort.csv")
    if not a.preview:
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
    if not a.preview:
        check(
            counts.input_rows.sum() == 35756531
            and d.strict.sum() == 28613318
            and d.y.sum() == 21457
            and d.hit2.sum() == 261972
            and d.train2.sum() == 28853833
            and len(d) == 33084458,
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

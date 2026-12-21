"""Rebuild the scaffold split and score the seven ECFP4 models in Additional file 8."""

import argparse
import gc
import json
from importlib.metadata import version
from pathlib import Path

import cys_core as c
import numpy as np
import pandas as pd

ARMS = {
    "chem_context": ("context",),
    "full": ("window", "context"),
    "full_af": ("window", "context", "af"),
    "esm_replace_window": ("context", "esm"),
    "esm": ("window", "context", "esm"),
    "esm_af": ("window", "context", "esm", "af"),
    "esm_af_coverage": ("window", "context", "esm", "af_coverage"),
}


def assign(groups, k, seed):
    # Balance number of observations by group without using labels.
    counts = groups.value_counts()
    counts = counts[counts > 0]
    if len(counts) < k:
        raise ValueError(f"Only {len(counts)} groups for {k} folds")
    rng = np.random.default_rng(seed)
    order = counts.iloc[rng.permutation(len(counts))].sort_values(
        ascending=False, kind="stable"
    )
    sizes = np.zeros(k, dtype=np.int64)
    mapping = {}
    for key, n in order.items():
        fold = int(np.argmin(sizes))
        sizes[fold] += n
        mapping[key] = fold
    return groups.map(mapping).to_numpy()


def partitions(d, k, seed):
    fold = assign(d.scaffold, k, seed).astype(int)
    mapping = d[["compound_id", "scaffold"]].drop_duplicates().copy()
    mapping["fold"] = fold[mapping.index.to_numpy()]
    c.check(mapping.compound_id.is_unique, "Compound spans scaffolds")
    audits = []
    for f in range(k):
        mask = fold == f
        hits = int(d.y.to_numpy()[mask].sum())
        n = int(mask.sum())
        audits.append(
            dict(
                split="scaffold",
                fold=f,
                train=len(d) - n,
                test=n,
                train_hits=int(d.y.sum()) - hits,
                test_hits=hits,
                shared_scaffold=len(
                    set(mapping.loc[mapping.fold.eq(f), "scaffold"])
                    & set(mapping.loc[mapping.fold.ne(f), "scaffold"])
                ),
            )
        )
    return fold, mapping.sort_values("compound_id"), pd.DataFrame(audits)


def main(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    a.low, a.high, a.radius, a.seed = 1.2, 4.0, 10, 314
    st = c.FeatureStore(a, out)
    d = c.observations(a, st, out)
    fold, mapping, audit = partitions(d, a.folds, a.seed)
    mapping.to_csv(out / "compound_folds.csv", index=False)
    audit.to_csv(out / "fold_counts.csv", index=False)
    print(audit.to_string(index=False), flush=True)
    if not a.other_cohort:
        ref = Path(__file__).resolve().parents[1] / "results"
        archived = pd.read_csv(ref / "fold_audit.csv")
        c.check(
            np.array_equal(
                audit[["fold", "test", "test_hits", "shared_scaffold"]].values,
                archived[["fold", "rows", "hits", "shared_scaffolds"]].values,
            ),
            "Fold counts differ from the paper. Inspect fold_counts.csv before any fitting.",
        )
        expected = pd.read_csv(ref / "cohort_counts.csv").sort_values("study_id")
        actual = pd.read_csv(out / "cohort_counts.csv").sort_values("study_id")
        c.check(
            np.array_equal(expected.values, actual.values),
            "Cohort counts differ from paper.",
        )
    # Bind the split to row order, labels and feature matrices, before expensive fits.
    compounds = pd.read_csv(a.merged / "compounds.csv", keep_default_na=False)
    compounds = compounds[compounds.structure_valid.astype(str).str.lower().eq("true")]
    blocks = c.features(compounds, st.chem, st.blocks)
    signature = c.alignment_state(d, fold.astype(np.int16), blocks, st).hexdigest()
    del blocks
    (out / "alignment.sha256").write_text(signature)
    if not a.other_cohort:
        expected_signature = json.loads((ref / "Analysis_record.json").read_text())[
            "site_benchmark"
        ]["alignment"]
        c.check(
            signature == expected_signature,
            "Combined fold, cohort and feature digest differs from the archived run. Check source versions, row order, FASTA and dependencies. See docs/REPRODUCE.md.",
        )
        c.log("Archived fold, cohort and feature alignment verified")
    if a.folds_only:
        return
    cache = c.load_sites(st, a)
    st.blocks["af_coverage"] = st.blocks["af"][:, :1]
    files = [
        a.fasta,
        a.esm,
        a.af,
        out / "compound_folds.csv",
        *[
            a.merged / name
            for name in (
                "compounds.csv",
                "site_annotations.csv.gz",
                "ml_condition_training.csv.gz",
            )
        ],
    ]
    manifest = dict(
        args=dict(
            vars(a),
            methods="lightgbm",
            arms=",".join(ARMS),
            splits="scaffold",
            max_train=0,
        ),
        input_sha256={str(p): c.digest(p) for p in files},
        site_cache=cache,
        versions={
            p: version(p)
            for p in ["scikit-learn", "numpy", "pandas", "rdkit", "scipy", "lightgbm"]
        },
    )
    (out / "manifest.json").write_text(json.dumps(manifest, default=str, indent=2))
    stats = []
    for f in range(a.folds):
        tr, te = d.iloc[np.flatnonzero(fold != f)], d.iloc[np.flatnonzero(fold == f)]
        pred = te[[c.ID, *c.META, "y"]].copy()
        for arm, keys in ARMS.items():
            c.log("Fold", f, arm)
            st.mode = keys
            scores = c.predict(st, st.blocks["chiral"], tr, te, a.seed, a.jobs)
            pred[arm + "__lightgbm"] = scores
            stats.append(
                dict(
                    split="scaffold",
                    fold=f,
                    arm=arm,
                    method="lightgbm",
                    study="ALL",
                    **c.metrics(te.y, scores),
                )
            )
            gc.collect()
        pred.to_csv(
            c.path(out, f),
            index=False,
            compression={"method": "gzip", "compresslevel": 1},
        )
        del pred, tr, te
        pd.DataFrame(stats).to_csv(out / "metrics.csv", index=False)
    audit.assign(fitted_train_rows=audit.train, status="scored").to_csv(
        out / "split_audit.csv", index=False
    )
    (out / "COMPLETE").write_text("Done\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name, value in dict(
        merged=c.MERGED, fasta=c.FASTA, esm=c.ESM, af=c.AF, out=c.BASE
    ).items():
        p.add_argument("--" + name, type=Path, default=value)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--folds-only", action="store_true")
    p.add_argument(
        "--other-cohort",
        action="store_true",
        help="Disable published count checks for software tests on different data",
    )
    main(p.parse_args())

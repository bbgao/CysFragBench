"""Steps 1B and 2. Read only the archived development predictions. No fitting."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cys_core as c
import numpy as np
import pandas as pd
from rdkit import Chem


def arm_name(k):
    return k if "__" in k else k + "__window"


SOURCES = [(k, arm_name(k)) for k in c.ARCHIVE_ARMS] + [
    (k, k) for k in c.ARMS if not k.endswith("__window")
]
EXTRA = ["full_af", "esm_replace_window", "esm", "esm_af", "esm_af_coverage"]
KEY = ["study_id", "condition_id", "site_id"]
PAIR = ["study_id", "condition_id", "fold", "lo", "hi"]
CHECK = c.check


def stereo_registry(merged, comp):
    x = pd.read_csv(merged / "compound_aliases.csv", dtype=str, keep_default_na=False)
    x = x.loc[
        x.pair_mapping_status.eq("verified_reciprocal") & x.pair_group_id.ne(""),
        ["study_id", "compound_id", "pair_group_id"],
    ].drop_duplicates()
    CHECK(
        not x.duplicated(["study_id", "compound_id"]).any(),
        "Ambiguous verified aliases",
    )
    registry = comp.set_index("compound_id")
    audit = []
    for (study, pair), g in x.groupby(["study_id", "pair_group_id"]):
        ids = sorted(g.compound_id)
        row = dict(
            study_id=study,
            pair_group_id=pair,
            n_compounds=len(ids),
            accepted=False,
            reason="not_two_registered_compounds",
        )
        if len(ids) == 2 and set(ids) <= set(registry.index):
            mols = [
                Chem.MolFromSmiles(s)
                for s in registry.loc[ids, "canonical_isomeric_smiles"]
            ]
            iso = [Chem.MolToSmiles(m, True) for m in mols]
            graph = [Chem.MolToSmiles(m, False) for m in mols]
            # Remove stereochemistry explicitly while retaining isotopes.
            copies = [Chem.Mol(m) for m in mols]
            for m in copies:
                Chem.RemoveStereochemistry(m)
            defined = [
                all(
                    str(z.specified) == "Specified" for z in Chem.FindPotentialStereo(m)
                )
                for m in mols
            ]
            same = (
                graph[0] == graph[1]
                and len(set(map(Chem.MolToSmiles, copies))) == 1
                and registry.loc[ids, "connectivity_id"].nunique() == 1
            )
            reason = (
                "different_connectivity"
                if not same
                else "same_structure"
                if iso[0] == iso[1]
                else "unspecified_stereo"
                if not all(defined)
                else "verified"
            )
            row.update(
                lo=ids[0],
                hi=ids[1],
                smiles_lo=iso[0],
                smiles_hi=iso[1],
                accepted=reason == "verified",
                reason=reason,
            )
        audit.append(row)
    CHECK(len(audit) > 0, "No verified reciprocal aliases. Check compound_aliases.csv.")
    audit = pd.DataFrame(audit)
    valid = audit.loc[audit.accepted, ["study_id", "pair_group_id"]]
    return x.merge(valid, on=["study_id", "pair_group_id"]), audit


def get_pairs(te, prior, aliases, f):
    # Retain group sizes before filtering out non-paired compounds.
    te = te.reset_index(drop=True)
    te["row"] = np.arange(len(te))
    grouped = te.groupby(KEY, observed=True, sort=False)
    te["n"] = grouped.y.transform("size")
    te["prior"] = te.site_id.map(prior).astype("float64").fillna(0).astype(int)
    pos = te[te.y.eq(1)]
    # Match verified pairs only at common sites, including concordant outcomes for coverage.
    matched = te.merge(aliases, on=["study_id", "compound_id"], validate="many_to_one")
    stereo_key = KEY + ["pair_group_id"]
    matched = matched[matched.duplicated(stereo_key, keep=False)]
    CHECK(
        not matched.duplicated(stereo_key + ["compound_id"]).any(),
        "Repeated stereopair member",
    )
    left = matched.sort_values("compound_id").drop_duplicates(stereo_key)
    right = matched.sort_values("compound_id").drop_duplicates(stereo_key, keep="last")
    s = left.merge(
        right[stereo_key + ["row", "compound_id", "connectivity", "y"]],
        on=stereo_key,
        suffixes=("", "_other"),
        validate="one_to_one",
    )
    CHECK(s.connectivity.eq(s.connectivity_other).all(), "Connectivity mismatch")
    s["sum_y"] = s.y + s.y_other
    counts = (
        s.groupby(["study_id", "sum_y"], observed=True)
        .size()
        .reset_index(name="matched_rows")
    )
    counts["fold"] = f
    s = s[s.sum_y.eq(1)].copy()
    s["win"] = np.where(s.y.eq(1), s.row, s.row_other)
    s["loss"] = np.where(s.y.eq(1), s.row_other, s.row)
    s = s.rename(
        columns={"compound_id": "lo", "compound_id_other": "hi", "y": "direction"}
    )
    s["fold"] = f
    # Inner join only active groups with their measured negatives.
    a = pos[(pos.prior >= 1) & (pos.n >= 25)].copy()
    b = te[te.y.eq(0) & te.site_id.isin(a.site_id.unique())]
    q = a.merge(b[KEY + ["row", "compound_id"]], on=KEY, suffixes=("", "_neg"))
    q = q.rename(columns={"row": "win", "row_neg": "loss"})
    first = q.compound_id.to_numpy() < q.compound_id_neg.to_numpy()
    q["lo"] = np.where(first, q.compound_id, q.compound_id_neg)
    q["hi"] = np.where(first, q.compound_id_neg, q.compound_id)
    q["direction"] = first.astype(int)
    q["fold"] = f
    q = q[q.groupby(PAIR, observed=True).direction.transform("nunique").eq(2)]
    keep = PAIR + ["site_id", "protein", "direction", "prior", "n", "win", "loss"]
    return q[keep].copy(), s[keep + ["pair_group_id"]].copy(), counts


def add_scores(a, f, te, rev, stereo):
    def add(arm, scores):
        for t in (rev, stereo):
            w = t.win.to_numpy(dtype=int)
            l = t.loss.to_numpy(dtype=int)
            gap = scores[w] - scores[l]
            t[arm] = 0.5 + 0.5 * np.sign(gap)
            if t is stereo:
                t[arm + "__gap"] = gap

    for k, name in SOURCES:
        src = a.step1 if "__" in k else a.previous
        x, _ = c.load_previous(src, f, k, len(te))
        add(name, x)
    if a.extra:
        ref = c.read(a.extra, f, EXTRA)
        ids = ref.index.get_indexer(te.observation_id)
        CHECK(len(ids) == len(ref) and (ids >= 0).all(), "Extra benchmark ID mismatch")
        for col in c.META + ["y"]:
            CHECK(
                np.array_equal(ref[col].to_numpy()[ids], te[col].to_numpy()),
                "Extra benchmark mismatch " + col,
            )
        for k in EXTRA:
            add("archive__" + k, ref[k].to_numpy()[ids])
    for t in (rev, stereo):
        del t["win"], t["loss"]


def prep(a):
    b, store, comp, blocks, d, folds = c.rebuild(a, a.out)
    aliases, audit = stereo_registry(a.merged, comp)
    c.table(audit, a.out / "stereo_registry_audit.csv")
    scaff = store.chem.scaffold
    if a.extra:
        CHECK((a.extra / "COMPLETE").exists(), "Missing optional ESM/AF run")
    hits = d.loc[d.y.eq(1), ["site_id", "compound_id"]].copy()
    hits["fold"] = folds[d.y.eq(1).to_numpy()]
    dirs = [[], [], []]
    for f in b["folds"]:
        c.log("Collecting discordant comparisons in fold", f)
        prior = (
            hits.loc[hits.fold.ne(int(f))]
            .groupby("site_id", observed=True)
            .compound_id.nunique()
        )
        te = d.loc[folds == int(f), [c.ID, *c.META, "y"]].reset_index(drop=True)
        rv, st, ct = get_pairs(te, prior, aliases, f)
        add_scores(a, f, te, rv, st)
        for parts, t in zip(dirs, [rv, st, ct]):
            parts.append(t)
        c.log("Reversal rows", len(rv), "stereo discordances", len(st))
        del te
    for file, parts in zip(["reversal_rows", "stereo_rows", "stereo_counts"], dirs):
        t = pd.concat(parts, ignore_index=True)
        if file != "stereo_counts":
            for k in ["lo", "hi"]:
                t["scaf_" + k] = t[k].map(scaff)
            CHECK(t[["scaf_lo", "scaf_hi"]].notna().all().all(), "Missing scaffold")
        c.table(t, a.out / (file + ".csv.gz"))


def structure(t, keys):
    # Sort for fast repeated weighted averages. A direction is a stratum inside a pair.
    part = keys + (["direction"] if keys == PAIR else [])
    t = t.sort_values(part, kind="stable").reset_index(drop=True)
    starts = np.flatnonzero(~t.duplicated(part))
    pair_starts = np.flatnonzero(~t.duplicated(keys))
    pairs = t.iloc[pair_starts]
    if keys == PAIR:
        CHECK(len(starts) == 2 * len(pairs), "Missing reversal direction")
    return t, starts, pairs


def calculate(t, arms, kind, reps, seed):
    keys = PAIR if kind == "reversal" else ["lo", "hi"]
    t, starts, pairs = structure(t, keys)
    prot, prots = pd.factorize(t.protein, sort=True)
    ix, scafs = pd.factorize(pd.concat([pairs.scaf_lo, pairs.scaf_hi]), sort=True)
    lo, hi = ix.reshape(2, -1)
    credits = t[arms].to_numpy(float)
    CHECK(np.isin(credits, [0, 0.5, 1]).all(), "Bad ranking credits")

    def means(w):
        z = (
            np.add.reduceat(credits * w[:, None], starts, axis=0)
            / np.add.reduceat(w, starts)[:, None]
        )
        return (z[::2] + z[1::2]) / 2 if kind == "reversal" else z

    mu = means(np.ones(len(t)))
    point = mu.mean(axis=0)
    # Positive multiplier weights preserve both experimentally observed directions.
    # Use the same weights for all models and each appearance of a cluster.
    rng = np.random.default_rng(seed)
    draws = {k: np.empty((reps, len(arms))) for k in ["protein", "scaffold", "crossed"]}
    for it in range(reps):
        w = rng.exponential(size=len(prots))[prot]
        v = rng.exponential(size=len(scafs))
        q = v[lo] * np.where(lo == hi, 1.0, v[hi])
        q /= q.sum()
        z = means(w)
        draws["protein"][it] = z.mean(axis=0)
        draws["scaffold"][it] = np.einsum("i,ij->j", q, mu)
        draws["crossed"][it] = np.einsum("i,ij->j", q, z)
        if (it + 1) % 100 == 0:
            c.log("  multiplier draws", it + 1, "of", reps)
    sizes = np.diff(np.r_[starts, len(t)])
    common = dict(
        rows=len(t),
        units=len(pairs),
        sites=t.site_id.nunique(),
        proteins=len(prots),
        scaffolds=len(scafs),
        singleton_strata=int((sizes == 1).sum()),
        strata=len(starts),
    )
    summary = []
    for j, arm in enumerate(arms):
        row = dict(
            **common,
            arm=arm,
            accuracy=point[j],
            row_accuracy=credits[:, j].mean(),
            wins=int((credits[:, j] == 1).sum()),
            ties=int((credits[:, j] == 0.5).sum()),
            losses=int((credits[:, j] == 0).sum()),
        )

        def interval(row, values, prefix):
            for scheme, x in values.items():
                enough = {
                    "protein": len(prots),
                    "scaffold": len(scafs),
                    "crossed": min(len(scafs), len(prots)),
                }
                l, h = (
                    np.quantile(x, [0.025, 0.975])
                    if enough[scheme] >= 2 and len(pairs) > 1
                    else (np.nan, np.nan)
                )
                row[prefix + scheme + "_low"] = l
                row[prefix + scheme + "_high"] = h

        interval(row, {k: x[:, j] for k, x in draws.items()}, "")
        if kind == "reversal":
            control = arm.split("__")[0] + "__fragment"
            if control not in arms:
                control = "physchem16__fragment"
        else:
            control = "ecfp4_achiral__window"
        i = arms.index(control)
        row.update(control=control, delta=point[j] - point[i])
        interval(row, {k: x[:, j] - x[:, i] for k, x in draws.items()}, "delta_")
        summary.append(row)
    return pd.DataFrame(summary), pd.concat(
        [pairs[keys].reset_index(drop=True), pd.DataFrame(mu, columns=arms)], axis=1
    )


def summarize(a, arms):
    rv = pd.read_csv(a.out / "reversal_rows.csv.gz", keep_default_na=False)
    st = pd.read_csv(a.out / "stereo_rows.csv.gz", keep_default_na=False)
    original = pd.read_csv(a.step1 / "reversals.csv")
    CHECK(len(rv) > 0, "No reversal comparisons")
    out = []
    unit = []
    for kind, data in [
        ("reversal", rv),
        ("stereo", st),
        ("stereo_ge1", st[st.prior >= 1]),
    ]:
        for study, g in [("ALL", data), *data.groupby("study_id")]:
            if g.empty:
                continue
            c.log(kind, study, len(g), "rows")
            res, per = calculate(g, arms, kind, a.reps, a.seed)
            if kind == "reversal":
                ref = original[original.study == study].set_index("arm").loc[c.ARMS]
                our = res.set_index("arm").loc[c.ARMS]
                CHECK(
                    np.allclose(our.accuracy, ref.balanced_accuracy, atol=1e-10, rtol=0)
                    and (our.units == ref.pair_contexts).all()
                    and (our.rows == ref.site_pair_rows).all(),
                    "Reversal results do not reproduce Step 1",
                )
                CHECK(
                    np.allclose(
                        our.loc[
                            [x for x in c.ARMS if x.endswith("__fragment")]
                        ].accuracy,
                        0.5,
                    ),
                    "Control failed",
                )
            out.append(res.assign(analysis=kind, study=study))
            if kind != "reversal":
                unit.append(per.assign(analysis=kind, study=study))
    result = pd.concat(out, ignore_index=True)
    files = [
        "settings.json",
        "stereo_rows.csv.gz",
        "stereo_counts.csv.gz",
        "stereo_registry_audit.csv",
    ]
    for kind in ("reversal", "stereo"):
        df = result[result.analysis.str.startswith(kind)]
        name = kind + "_summary.csv"
        c.table(df, a.out / name)
        files.append(name)
        print(
            df[df.study == "ALL"][
                [
                    "analysis",
                    "arm",
                    "units",
                    "accuracy",
                    "crossed_low",
                    "crossed_high",
                    "ties",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )
    if unit:
        c.table(pd.concat(unit), a.out / "per_stereo_pair.csv")
        files.append("per_stereo_pair.csv")
        if not st["ecfp4_achiral__window"].eq(0.5).all():
            c.log(
                "WARNING: achiral model breaks ties, inspect stereo_rows before interpretation."
            )
    else:
        c.log("No eligible stereo discordances. See registry and coverage.")
    c.finish(a.out, "preference_summary", files)


def main(a):
    b = c.receipt(a)
    arms = [k for _, k in SOURCES] + (
        ["archive__" + k for k in EXTRA] if a.extra else []
    )
    if a.task == "check":
        for f in b["folds"]:
            for k, _ in SOURCES:
                src = a.step1 if "__" in k else a.previous
                for ext in (".json", ".npy"):
                    CHECK(
                        (src / f"fold{f}_{k}{ext}").exists(),
                        f"Missing fold {f} {k} {ext}",
                    )
            CHECK(
                (a.previous / f"ids_{f}.csv.gz").exists()
                and c.path(a.base, f).is_file(),
                "Missing base predictions or IDs",
            )
            if a.extra:
                CHECK(c.path(a.extra, f).exists(), "Missing extra score file")
        c.log(
            "File check passed.",
            len(arms),
            "models. Full ID and hash checks occur during run.",
        )
        return
    config = dict(
        arms=arms,
        reps=a.reps,
        seed=a.seed,
        alignment=b["alignment"],
        step1=c.digest(a.step1 / "manifest.json"),
        aliases=c.digest(a.merged / "compound_aliases.csv"),
        code=c.digest(Path(__file__)),
        core=c.digest(Path(c.__file__)),
        extra=str(a.extra),
    )
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = a.out / "settings.json"
    if cfg.exists():
        CHECK(c.js(cfg) == config, "Use fresh --out for different settings.")
    else:
        CHECK(not any(a.out.iterdir()), "Use a fresh output folder")
        c.save(cfg, config)
    if (a.out / "COMPLETE").exists() and (a.out / "preference_summary.zip").exists():
        c.log("Already complete", a.out)
        return
    marker = a.out / "prepared.json"
    if not marker.exists():
        prep(a)
        c.save(marker, {f.name: c.digest(f) for f in a.out.glob("*rows.csv.gz")})
    for file, h in c.js(marker).items():
        CHECK(c.digest(a.out / file) == h, "Prepared comparison rows changed")
    summarize(a, arms)


if __name__ == "__main__":
    p = c.parser()
    p.add_argument("--task", choices=["check", "run"], default="check")
    p.add_argument(
        "--extra",
        type=Path,
        help="Optional run_esm_af_v1 to add five archived site models",
    )
    p.add_argument("--out", type=Path, default=c.PROJECT / "preference_v1")
    main(p.parse_args())

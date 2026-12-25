"""CysFragBench post hoc chemical similarity audit. No fitting or network requests."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator as FG
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(".")
AF = ROOT / "work"
DEFAULT_RUNS = AF / "revision_runs_v1"
KEY = ["study_id", "condition_id", "site_id"]
CUTS = (0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
BINS = (
    "[0,.40)",
    "[.40,.50)",
    "[.50,.60)",
    "[.60,.70)",
    "[.70,.80)",
    "[.80,.90)",
    "[.90,1]",
)
LABELS = {
    "Gygi2021": "Kuljanin",
    "Gygi2024": "Yang",
    "CysLENS_2026": "Singh",
    "ALL": "ALL",
}
# Same nonexclusive SMARTS as revision_core.py.
WARHEADS = {
    "chloroacetamide": "[Cl]-[CH2]-C(=O)N",
    "bromoacetamide": "[Br]-[CH2]-C(=O)N",
    "iodoacetamide": "[I]-[CH2]-C(=O)N",
    "acrylamide_family": "[C;!a]=[C;!a]-C(=O)N",
    "propiolamide_family": "[C]#[C]-C(=O)N",
    "unsaturated_ester": "[C;!a]=[C;!a]-C(=O)O[#6]",
    "vinyl_sulfone_family": "[C;!a]=[C;!a]-S(=O)(=O)[#6]",
    "maleimide": "O=C1C=CC(=O)N1",
    "sulfonyl_fluoride": "S(=O)(=O)F",
    "epoxide": "[O;r3]1[C;r3][C;r3]1",
    "nitrile": "[C]#N",
    "disulfide": "[S;X2]-[S;X2]",
}


def log(*args):
    print(datetime.now().strftime("%H:%M:%S"), *args, flush=True)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_table(z, name):
    with z.open(name + ".csv") as stream:
        return pd.read_csv(stream, keep_default_na=False)


def structures(path, mapping):
    reg = pd.read_csv(path, keep_default_na=False, low_memory=False)
    reg = reg[reg.structure_valid.astype(str).str.lower().eq("true")]
    check(reg.compound_id.is_unique, "Duplicate structure IDs")
    reg = reg.set_index("compound_id")
    check(
        mapping.compound_id.is_unique and set(mapping.compound_id) <= set(reg.index),
        "Missing, duplicated or invalid compound in the fold map",
    )
    patterns = {k: Chem.MolFromSmarts(s) for k, s in WARHEADS.items()}
    mols, rows = [], []
    for rec in mapping.itertuples():
        smi = reg.at[rec.compound_id, "canonical_isomeric_smiles"]
        mol = Chem.MolFromSmiles(smi)
        check(mol is not None and mol.GetNumAtoms(), f"Bad structure {rec.compound_id}")
        sc = (
            MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            or "__acyclic__"
        )
        check(
            sc == rec.scaffold,
            f"Scaffold mismatch for {rec.compound_id}. Check input and RDKit version.",
        )
        flags = {key: int(mol.HasSubstructMatch(q)) for key, q in patterns.items()}
        flags["unassigned"] = int(not any(flags.values()))
        rows.append(flags)
        mols.append(mol)
    # Chiral binary Morgan is the primary metric. Achiral is a sensitivity check.
    sims = {}
    for key, chiral in [("chiral", True), ("achiral", False)]:
        gen = FG.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=chiral)
        fps = [gen.GetFingerprint(m) for m in mols]
        check(all(fp.GetNumOnBits() for fp in fps), "Empty Morgan fingerprint")
        s = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps) for fp in fps])
        check(
            np.allclose(s, s.T) and np.all(np.diag(s) == 1),
            "Fingerprint matrix failure",
        )
        sims[key] = s
        log(
            key,
            len(mols),
            "structures, mean on bits",
            round(np.mean([x.GetNumOnBits() for x in fps]), 4),
        )
    return sims, pd.DataFrame(rows)


def neighbors(mapping, sims, active, flags):
    """active is True ONLY for compounds with at least one strict training-capable row."""
    fold = mapping.fold.to_numpy()
    check(
        mapping.groupby("scaffold").fold.nunique().max() == 1,
        "Scaffold shared by folds",
    )
    check(mapping.compound_id.is_unique, "Compound shared by folds")
    valid = (fold[:, None] != fold[None, :]) & np.asarray(active)[None, :]
    check(valid.any(axis=1).all(), "Empty training library")
    out = pd.concat(
        [mapping.reset_index(drop=True), flags.reset_index(drop=True)], axis=1
    )
    out["strict_compound"] = active
    out["n_training_compounds"] = valid.sum(axis=1)
    for key, s in sims.items():
        masked = np.where(valid, s, -1.0)
        pos = masked.argmax(axis=1)
        m = masked.max(axis=1)
        out[key] = m
        out[key + "_neighbor"] = out.compound_id.to_numpy()[pos]
        out[key + "_ties"] = (masked == m[:, None]).sum(axis=1)
        check((fold != fold[pos]).all(), "Neighbor in test fold")
        out[key + "_bin"] = np.take(BINS, np.searchsorted(CUTS, m, side="right"))
    return out


def verify_index(z, tag, path, ids=None):
    m = (
        load_table(z, tag + "/compound_folds")
        .sort_values("compound_id")
        .reset_index(drop=True)
    )
    check(set(m.fold) == set(range(5)) and m.compound_id.is_unique, "Invalid fold map")
    check(m.groupby("scaffold").fold.nunique().max() == 1, "Leaking scaffold")
    if ids is not None:
        check(np.array_equal(m.compound_id, ids), "Compound registry changed")
    cfg = json.loads(z.read("settings.json"))
    check(
        not cfg["preview"] and cfg["k"] == 5 and cfg["trees"] == 300,
        "Use full revision outputs",
    )
    check(sha(path) == cfg["files"][2], "compounds.csv differs from the revision run")
    return m


def read_cohort(merged, runs, z, mapping):
    """Validate the paired condition/site keys, preserving input order exactly."""
    src = merged / "ml_condition_training.csv.gz"
    cfg = json.loads(z.read("settings.json"))
    log("Checking the compressed input hash")
    check(sha(src) == cfg["files"][4], "Training file differs from the revision input")
    audit = pd.read_csv(
        runs / "sequence_audit.csv.gz",
        usecols=["condition_id", "site_id", "validation", "accession"],
        keep_default_na=False,
        dtype=str,
    )
    audit = audit.loc[audit.validation == "valid"]
    check(
        audit.groupby("site_id").accession.nunique().max() == 1,
        "Inconsistent protein mapping",
    )
    lookup = (
        audit.drop_duplicates("site_id")
        .set_index("site_id")
        .accession.str.replace(r"-\d+$", "", regex=True)
    )
    keys = ["condition_id", "site_id"]
    ok = audit[keys].drop_duplicates().assign(known=1)
    ix = pd.Index(mapping.compound_id)
    chunks = []
    cols = KEY + ["observation_id", "compound_id", "competition_ratio"]
    for i, b in enumerate(
        pd.read_csv(src, usecols=cols, chunksize=200000, keep_default_na=False)
    ):
        if i % 10 == 0:
            log("Reading input rows", f"{200000 * i:,}")
        b = b.merge(ok, on=keys, how="left", sort=False, validate="many_to_one")
        b = b.loc[b.known.eq(1)].copy()
        cr = pd.to_numeric(b.pop("competition_ratio"), errors="raise")
        check((np.isfinite(cr) & (cr > 0)).all(), "Invalid ratio")
        b["y"] = (cr >= 4).astype(np.uint8)
        b["strict"] = (cr <= 1.2) | (cr >= 4)
        b["ci"] = ix.get_indexer(b.pop("compound_id")).astype(np.int32)
        check((b.ci >= 0).all(), "Unmapped compound")
        for k in KEY:
            b[k] = b[k].astype("category")
        chunks.append(b.drop(columns="known"))
    for k in KEY:
        levels = sorted(set().union(*(set(x[k].cat.categories) for x in chunks)))
        for x in chunks:
            x[k] = x[k].cat.set_categories(levels)
    d = pd.concat(chunks, ignore_index=True)
    del chunks
    base = mapping.fold.to_numpy(dtype=np.int16)[d.ci.to_numpy()]
    h = hashlib.sha256(base.tobytes())
    for i in range(0, len(d), 300000):
        h.update(
            pd.util.hash_pandas_object(
                d.observation_id.iloc[i : i + 300000], index=False
            )
            .to_numpy()
            .tobytes()
        )
    check(
        h.hexdigest() == json.loads(z.read("row_order.json"))["row_order_sha256"],
        "Observation order hash mismatch. Use original audit, inputs and pandas environment.",
    )
    d.drop(columns="observation_id", inplace=True)
    check(not d.duplicated(KEY + ["ci"]).any(), "Duplicate group-compound record")
    d["protein"] = d.site_id.map(lookup).astype("category")
    check(d.protein.notna().all(), "Missing protein")
    log(
        "Matched ordered observations",
        len(d),
        "strict",
        d.strict.sum(),
        "hits",
        d.y.sum(),
    )
    return d


def checkpoint(z, runs, tag, f, arm, strict, load=True):
    name = f"f{f}_{arm}_"
    entries = [
        f"{tag}/{name}{k}.json"
        for k in ("strict", "measured")
        if f"{tag}/{name}{k}.json" in z.namelist()
    ]
    check(len(entries) == 1, f"Missing or ambiguous metadata for {tag}/{name}")
    entry = entries[0]
    r = json.loads(z.read(entry))
    domain = r["domain"]
    path = (runs / "fits" / entry).with_suffix(".npy")
    check(path.is_file(), f"Missing {path}. Restore the original fits directory.")
    seed = int(tag.split("_")[1]) if tag.startswith("model_") else 314
    check(
        r["arm"] == arm
        and r["fold"] == f
        and r["model_seed"] == seed
        and path.stem == name + domain,
        "Checkpoint metadata mismatch " + str(path),
    )
    if not load:
        return domain
    check(sha(path) == r["sha256"], "Prediction checksum mismatch " + str(path))
    x = np.load(path, allow_pickle=False)
    check(
        x.shape == ((len(strict) if domain == "measured" else int(strict.sum())),)
        and np.isfinite(x).all()
        and x.min() >= 0
        and x.max() <= 1,
        "Invalid scores " + str(path),
    )
    if domain == "strict":
        y = np.full(len(strict), np.nan)
        y[strict] = x
        return y
    return x


def top(y, score, sim, details=False):
    """Exact expectation over all score ties. Split success by FIRST retrieved hit."""
    threshold = np.partition(score, -5)[-5]
    above = score > threshold
    tied = score == threshold
    n = int(tied.sum())
    k = 5 - int(above.sum())
    h = int(y[tied].sum())
    b = int(y[above].sum())
    success = 1.0 if b else 1.0 - math.comb(n - h, k) / math.comb(n, k)
    hits = b + k * h / n
    if not details:
        return success, hits
    first = np.zeros(len(BINS))
    if success > 0:
        best = score[y == 1].max()
        pick = (score == best) & (y == 1)
        first = np.bincount(
            np.searchsorted(CUTS, sim[pick], side="right"), minlength=len(BINS)
        )
        first = first * success / first.sum()
    return success, hits, first


def retrieved(y, score):
    """Each positive receives the probability of occupying any top-five slot."""
    boundary = np.partition(score, -5)[-5]
    best = score > boundary
    ties = score == boundary
    return (best.astype(float) + ties * ((5 - best.sum()) / ties.sum()))[y == 1]


def outcome(y, score, sim, details=False):
    n = len(y)
    h = int(y.sum())
    row = dict(n=n, hits=h, random=1 - math.comb(n - h, 5) / math.comb(n, 5))
    for arm, x in score.items():
        detail = details and arm in ("D", "DWE", "ID")
        if h:
            v = top(y, x, sim, detail)
        else:
            v = (0.0, 0.0, np.zeros(len(BINS)))
        row[arm] = v[0]
        row[arm + "_hits5"] = v[1]
        if detail:
            row.update({f"{arm}_first_{j}": float(w) for j, w in enumerate(v[2])})
    return row


def score_groups(te, prior, preds, near, sim_matrix, f, expanded, cuts):
    # One site can occur in several studies and folds. Use ONLY out-of-fold prior hits.
    sub = te.loc[te.site_id.isin(prior)].copy()
    counts = sub.groupby(KEY, observed=True, sort=False)
    sub = sub.loc[
        (counts.ci.transform("size") if expanded else counts.strict.transform("sum"))
        >= 25
    ]
    ordered = sub.sort_values(KEY, kind="stable")
    indices = ordered.index.to_numpy()
    ns = ordered.groupby(KEY, observed=True, sort=True).size()
    # Derive boundaries directly from ordered rows, avoiding assumptions about category order.
    codes = ordered.groupby(KEY, observed=True, sort=False).ngroup().to_numpy()
    start = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
    if not len(ordered):
        return [], [], []
    check(len(start) == len(ns), "Non-contiguous groups")
    info = ordered.iloc[start][KEY + ["protein"]].astype(object).to_dict("records")
    cn = ordered.ci.to_numpy()
    labels = ordered.y.to_numpy()
    strict = ordered.strict.to_numpy()
    nn = near.chiral.to_numpy()
    rows = []
    restrictions = []
    positives = []
    for j, (l, r) in enumerate(zip(start, np.r_[start[1:], len(cn)])):
        if (j + 1) % 3000 == 0:
            log("Fold", f, "groups", j + 1, "of", len(start))
        meta = info[j]
        site = meta["site_id"]
        pos = prior[site]
        meta.update(fold=f, prior_hits=len(pos))
        sl = slice(l, r)
        hit = labels[sl]
        test = cn[sl]
        local = sim_matrix[np.ix_(test, pos)].max(axis=1)
        s = nn[test]
        check((local <= s + 1e-12).all(), "Training neighbor mismatch")
        good = strict[sl]
        if good.sum() >= 25:
            y = hit[good]
            sim = s[good]
            scores = {k: v[indices[sl][good]] for k, v in preds.items()}
            scores["NN"] = local[good]
            full = outcome(y, scores, sim, True)
            row = dict(
                meta,
                panel="I",
                **full,
                mean_similarity=sim.mean(),
                max_similarity=sim.max(),
                max_prior_hit_similarity=local[good].max(),
            )
            rows.append(row)
            if y.sum():
                hitsim = sim[y == 1]
                rec = {k: retrieved(y, v) for k, v in scores.items()}
                for ii, u in enumerate(hitsim):
                    positives.append(
                        dict(
                            meta,
                            bin_index=int(np.searchsorted(CUTS, u, side="right")),
                            **{k: v[ii] for k, v in rec.items()},
                        )
                    )
            for cut in cuts:
                keep = sim < cut
                if keep.sum() < 25:
                    continue
                chosen = outcome(
                    y[keep], {k: v[keep] for k, v in scores.items()}, sim[keep]
                )
                restrictions.append(
                    dict(
                        meta,
                        panel="I",
                        cutoff=cut,
                        **chosen,
                        matched_D=full["D"],
                        matched_DWE=full["DWE"],
                    )
                )
        if expanded:
            scores = {k: preds[k][indices[sl]] for k in ("D", "DWE")}
            scores["NN"] = local
            check(
                all(np.isfinite(v).all() for v in scores.values()),
                "Expanded analysis requires measured scores",
            )
            rec = dict(
                meta,
                **outcome(hit, scores, s, True),
                mean_similarity=s.mean(),
                max_similarity=s.max(),
                max_prior_hit_similarity=local.max(),
            )
            rows.append(dict(rec, panel="III"))
            if good.sum() >= 25:
                rows.append(dict(rec, panel="II"))
    return rows, restrictions, positives


def slices(frame, folds=True):
    yield "ALL", "ALL", frame
    for k, b in frame.groupby("study_id", observed=True):
        yield k, "ALL", b
    if folds:
        for j, b in frame.groupby("fold", observed=True):
            yield "ALL", j, b
            for k, x in b.groupby("study_id", observed=True):
                yield k, j, x


def chemistry_reports(d, near):
    g = (
        d.loc[d.strict]
        .groupby(["study_id", "ci"], observed=True)
        .y.agg(["size", "sum"])
        .reset_index()
    )
    x = g.merge(near, left_on="ci", right_index=True, validate="many_to_one")
    stats = []
    cores = []
    war = []
    for study, fold, sub in slices(x):
        meta = dict(study=study, fold=fold)
        u = sub.drop_duplicates("ci")
        for fp in ("chiral", "achiral"):
            s = u[fp]
            vals = dict(
                meta,
                fingerprint=fp,
                compounds=len(u),
                scaffolds=u.scaffold.nunique(),
                rows=sub["size"].sum(),
                hits=sub["sum"].sum(),
                mean=s.mean(),
                p10=s.quantile(0.1),
                median=s.median(),
                p90=s.quantile(0.9),
                maximum=s.max(),
                row_weighted_mean=np.average(sub[fp], weights=sub["size"]),
                hit_weighted_mean=np.average(sub[fp], weights=sub["sum"])
                if sub["sum"].sum()
                else np.nan,
            )
            for cut in CUTS:
                vals[f"pct_ge_{int(cut * 100)}"] = 100 * (s >= cut).mean()
            stats.append(vals)
        for sc, q in sub.groupby("scaffold", observed=True):
            cores.append(
                dict(
                    meta,
                    scaffold=sc,
                    compounds=q.ci.nunique(),
                    rows=q["size"].sum(),
                    hits=q["sum"].sum(),
                    mean_chiral=q.drop_duplicates("ci").chiral.mean(),
                )
            )
        for flag in list(WARHEADS) + ["unassigned"]:
            q = sub.loc[sub[flag].eq(1)]
            war.append(
                dict(
                    meta,
                    warhead=flag,
                    compounds=q.ci.nunique(),
                    rows=q["size"].sum(),
                    hits=q["sum"].sum(),
                )
            )
    return {
        "similarity_distribution": pd.DataFrame(stats),
        "scaffold_composition": pd.DataFrame(cores),
        "warhead_composition": pd.DataFrame(war),
        "study_compounds": x[
            ["study_id", "compound_id", "fold", "size", "sum", "chiral", "achiral"]
        ].rename(columns={"size": "rows", "sum": "hits"}),
    }


def bootstrap(b, arms, reps):
    """Paired parent-protein resampling with all their groups kept together."""
    code, levels = pd.factorize(b.protein)
    m = len(levels)
    if m < 2 or reps == 0:
        return {k: (np.nan, np.nan) for k in arms}
    counts = np.bincount(code)
    dif = 100 * (b.DWE.to_numpy()[:, None] - b[arms].to_numpy())
    total = np.zeros((m, len(arms)))
    np.add.at(total, code, dif)
    rng = np.random.default_rng(314)
    a = []
    for j in range(0, reps, 40):
        sample = rng.integers(0, m, size=(min(reps - j, 40), m))
        a.append(total[sample].sum(axis=1) / counts[sample].sum(axis=1)[:, None])
    return dict(zip(arms, np.quantile(np.vstack(a), [0.025, 0.975], axis=0).T))


def compare(frame, cut, reps):
    results = []
    for study, fold, b in slices(frame):
        arms = [k for k in ("D", "ID", "DW", "NN") if k in b and b[k].notna().all()]
        ci = bootstrap(b, arms, reps if fold == "ALL" else 0)
        for k in arms:
            row = dict(
                study=study,
                fold=fold,
                panel=b.panel.iloc[0],
                exclude_ge=cut,
                baseline=k,
                candidate="DWE",
                groups=len(b),
                proteins=b.protein.nunique(),
                sites=b.site_id.nunique(),
                hit_groups=(b.hits > 0).sum(),
                candidates=b.n.sum(),
                hits=b.hits.sum(),
                baseline_pct=100 * b[k].mean(),
                DWE_pct=100 * b.DWE.mean(),
                random_pct=100 * b.random.mean(),
                net_successes=(b.DWE - b[k]).sum(),
                delta_pp=100 * (b.DWE - b[k]).mean(),
                low_pp=ci[k][0],
                high_pp=ci[k][1],
                baseline_precision5_pct=20 * b[k + "_hits5"].mean(),
                DWE_precision5_pct=20 * b.DWE_hits5.mean(),
            )
            if k == "D" and "matched_D" in b:
                row["unfiltered_same_groups_delta_pp"] = (
                    100 * (b.matched_DWE - b.matched_D).mean()
                )
                row["delta_change_pp"] = (
                    row["delta_pp"] - row["unfiltered_same_groups_delta_pp"]
                )
            results.append(row)
    return results


def decomposition(frame):
    rows = []
    for study, fold, b in slices(frame):
        for arm in ["D", "ID"]:
            if arm not in b or b[arm].isna().any():
                continue
            changes = []
            for j, label in enumerate(BINS):
                x = b[f"{arm}_first_{j}"].sum()
                y = b[f"DWE_first_{j}"].sum()
                changes.append(y - x)
                rows.append(
                    dict(
                        study=study,
                        fold=fold,
                        panel=b.panel.iloc[0],
                        baseline=arm,
                        first_hit_bin=label,
                        groups=len(b),
                        baseline_successes=x,
                        DWE_successes=y,
                        net_successes=y - x,
                        contribution_pp=100 * (y - x) / len(b),
                    )
                )
            check(
                np.isclose(sum(changes), (b.DWE - b[arm]).sum(), atol=1e-7),
                "Bin contributions do not sum",
            )
    return rows


def validate_groups(frame, expected):
    for r in expected.itertuples():
        if r.arm not in frame.columns:
            continue
        u = frame[(frame.panel == r.panel) & (frame.fold == r.fold)]
        if r.study != "ALL":
            u = u[u.study_id == r.study]
        check(
            len(u) == r.groups
            and u.n.sum() == r.candidates
            and u.hits.sum() == r.hits
            and u[r.arm].notna().all()
            and abs(u[r.arm].mean() * 100 - r.success_pct) < 1e-6,
            f"Archived outcome mismatch {r.panel} {r.fold} {r.study} {r.arm}",
        )


def analyze(d, mapping, sims, flags, z, runs, tag, expanded, cuts, reps, folder):
    fold = mapping.fold.to_numpy(dtype=np.int16)[d.ci.to_numpy()]
    check(
        hashlib.sha256(fold.tobytes()).hexdigest()
        == json.loads(z.read(tag + "/partition.json"))["partition_sha256"],
        "Wrong fold membership " + tag,
    )
    active = (
        np.bincount(d.ci.to_numpy()[d.strict.to_numpy()], minlength=len(mapping)) > 0
    )
    near = neighbors(mapping, sims, active, flags)
    out = chemistry_reports(d, near)
    out["compound_neighbors"] = near
    audit = load_table(z, tag + "/split_audit")
    arms = ["D", "DWE", "ID", "DW"] if tag == "reference" else ["D", "DWE"]
    expanded = expanded and tag == "reference"
    gr = []
    reduced = []
    positives = []
    hits = d.loc[d.y == 1, ["site_id", "ci"]].copy()
    hits["fold"] = fold[d.y.to_numpy() == 1]
    for r in audit.itertuples():
        f = int(r.fold)
        log("Run", tag, "fold", f, "checking held-out scores")
        te = d.loc[fold == f].reset_index(drop=True)
        strict = te.strict.to_numpy()
        check(
            len(te) == r.measured
            and strict.sum() == r.strict
            and te.y.sum() == r.hits
            and r.shared_scaffolds == 0,
            "Audit counts changed",
        )
        prior = (
            hits[hits.fold != f].groupby("site_id", observed=True).ci.unique().to_dict()
        )
        scores = {arm: checkpoint(z, runs, tag, f, arm, strict) for arm in arms}
        x, y, ph = score_groups(
            te, prior, scores, near, sims["chiral"], f, expanded, cuts
        )
        gr.extend(x)
        positives.extend(ph)
        reduced.extend(y)
        del te, scores, x, y
        gc.collect()
    t = pd.DataFrame(gr)
    del gr
    exp = load_table(z, "fold_results")
    if "run" in exp:
        exp = exp[exp.run == tag]
    if not expanded:
        exp = exp[exp.panel == "I"]
    check(
        set(exp.fold) == set(range(5)) and set(arms) <= set(exp.arm),
        "Incomplete archive",
    )
    validate_groups(t, exp)
    log("All supplied model and random fold metrics matched", tag)
    ph = pd.DataFrame(positives)
    check(len(ph) == t.loc[t.panel == "I", "hits"].sum(), "Hit totals differ")
    for arm in arms + ["NN"]:
        check(
            np.isclose(ph[arm].sum(), t.loc[t.panel == "I", arm + "_hits5"].sum()),
            "Recovered counts differ",
        )
    strata = []
    for bi, q in ph.groupby("bin_index"):
        for study, ff, b in slices(q):
            baselines = arms[:1] + arms[2:] + ["NN"]
            ci = bootstrap(b, baselines, reps if ff == "ALL" else 0)
            for arm in baselines:
                strata.append(
                    dict(
                        study=study,
                        fold=ff,
                        similarity_bin=BINS[bi],
                        baseline=arm,
                        hits=len(b),
                        proteins=b.protein.nunique(),
                        DWE_retrieved=b.DWE.sum(),
                        baseline_retrieved=b[arm].sum(),
                        DWE_recall_pct=100 * b.DWE.mean(),
                        baseline_recall_pct=100 * b[arm].mean(),
                        delta_recall_pp=100 * (b.DWE - b[arm]).mean(),
                        low_pp=ci[arm][0],
                        high_pp=ci[arm][1],
                    )
                )
    out["hit_recall_by_similarity"] = pd.DataFrame(strata)
    comp = []
    decomp = []
    for panel, b in t.groupby("panel"):
        comp.extend(compare(b, "none", reps))
        decomp.extend(decomposition(b))
    if reduced:
        red = pd.DataFrame(reduced)
        del reduced
        for cut, b in red.groupby("cutoff"):
            log("Novelty analysis: retain < ", cut, "eligible groups", len(b))
            comp.extend(compare(b, cut, reps))
    pairs = pd.DataFrame(comp)
    out["paired_success"] = pairs
    out["first_hit_contributions"] = pd.DataFrame(decomp)
    pooled = pairs.query(
        "baseline=='D' and study=='ALL' and fold=='ALL' and panel=='I'"
    )
    num = pooled.set_index("exclude_ge").groups.to_dict()
    out["coverage"] = pd.DataFrame(
        [
            dict(
                retain_below=cut,
                groups=num.get(cut, 0),
                excluded_groups=num["none"] - num.get(cut, 0),
            )
            for cut in cuts
        ]
    )
    folder.mkdir(exist_ok=True, parents=True)
    # Preserve all screening groups locally for later paired checks.

    for name, tab in out.items():
        tab.to_csv(folder / (name + ".csv"), index=False, float_format="%.12g")
    t.to_csv(folder / "groups_local.csv.gz", index=False, float_format="%.12g")
    main = pairs[
        (pairs.study == "ALL") & (pairs.fold == "ALL") & (pairs.baseline == "D")
    ]
    log(tag, "Success@5, DWE minus D")
    print(
        main[
            [
                "panel",
                "exclude_ge",
                "groups",
                "baseline_pct",
                "DWE_pct",
                "delta_pp",
                "low_pp",
                "high_pp",
            ]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    return pairs


def draw(folder, Figure):
    """Descriptive plots. Never use model scores to define the similarity strata."""
    df = pd.read_csv(folder / "study_compounds.csv")
    gains = pd.read_csv(folder / "paired_success.csv", dtype={"fold": str})
    cur = gains.query('baseline=="D" and panel=="I" and fold=="ALL"').copy()
    fig = Figure(figsize=(10.6, 7.7), layout="constrained")
    axes = fig.subplots(2, 2)
    colors = ["#19568b", "#00756b", "#c06a29", "#8b4b7e", "#64768a"]
    for ax, (study, name) in zip(axes.flat, LABELS.items()):
        x = df if study == "ALL" else df[df.study_id == study]
        for f, q in x.drop_duplicates("compound_id").groupby("fold"):
            a = np.sort(q.chiral.to_numpy())
            ax.step(
                np.r_[0, a, 1],
                np.r_[0, np.arange(1, len(a) + 1) / len(a), 1],
                where="post",
                label=f"Fold {f}  (n={len(a)})",
                lw=1.6,
                color=colors[int(f)],
            )
        ax.set(
            title=name,
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="Nearest training similarity",
            ylabel="Cumulative fraction of fragments",
        )
        ax.grid(alpha=0.14)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(
        "Chiral Morgan fingerprints  /  Maximum cross-fold Tanimoto similarity",
        fontsize=14,
    )
    fig.savefig(folder / "similarity_by_fold.pdf")
    fig = Figure(figsize=(10.6, 7.7), layout="constrained")
    axes = fig.subplots(2, 2)
    for ax, (study, name) in zip(axes.flat, LABELS.items()):
        q = cur[cur.study == study].copy()
        q["order"] = pd.to_numeric(q.exclude_ge, errors="coerce").fillna(1.1)
        q = q.sort_values("order", ascending=False)
        xx = np.arange(len(q))
        ax.axhline(0, color="#657383", lw=0.9)
        ax.vlines(xx, q.low_pp, q.high_pp, color=colors[0], lw=1.4)
        ax.scatter(xx, q.delta_pp, color=colors[0], label="Restricted set", s=30)
        ax.scatter(
            xx,
            q.unfiltered_same_groups_delta_pp,
            marker="D",
            facecolors="none",
            edgecolors=colors[2],
            label="Before removal, same groups",
            s=33,
        )
        ax.set_xticks(
            xx, ["All" if c == "none" else "<" + str(c) for c in q.exclude_ge]
        )
        ax.set(
            title=name,
            xlabel="Retained maximum similarity",
            ylabel="Change in Success@5 (pp)",
        )
        ax.grid(axis="y", alpha=0.15)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Window + ESM-2 vs chemical control  /  Pointwise 95% protein bootstrap intervals",
        fontsize=13,
    )
    fig.savefig(folder / "gain_by_cutoff.pdf")


def run(a):
    log(
        "Interpreter",
        sys.executable,
        "RDKit",
        rdBase.rdkitVersion,
        "pandas",
        pd.__version__,
    )
    log("Reading", a.runs)
    main = a.runs / "main_summary.zip"
    cp = a.merged / "compounds.csv"
    with ZipFile(main) as z:
        mapping = verify_index(z, "reference", cp)
        check(
            len(mapping) == 1226 and mapping.scaffold.nunique() == 354,
            "Unexpected reference registry",
        )
        cfg = json.loads(z.read("settings.json"))
        sims, flags = structures(cp, mapping)
        log("Registry and Murcko scaffolds verified", len(mapping))
        for name in ("sequence_audit.csv.gz", "fits/reference"):
            check((a.runs / name).exists(), "Missing " + str(a.runs / name))
        check(
            (a.merged / "ml_condition_training.csv.gz").is_file(),
            "Missing training table",
        )
        for fold in range(5):
            for arm in ("D", "DWE", "DW", "ID"):
                checkpoint(z, a.runs, "reference", fold, arm, None, False)
        if a.task == "check":
            log(
                "Quick check passed. Full hashes, observation alignment and outcomes are checked during run."
            )
            return
        out = a.out or AF / (
            "tanimoto_" + a.task + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        out.mkdir(parents=True, exist_ok=False)
        log("Output", out)
        d = read_cohort(a.merged, a.runs, z, mapping)
        records = []
        sources = {main.name: sha(main)}
        if a.task in ("run", "all"):
            x = analyze(
                d,
                mapping,
                sims,
                flags,
                z,
                a.runs,
                "reference",
                True,
                CUTS,
                a.reps,
                out / "reference",
            )
            records.append(x.assign(run="reference"))
        if a.task in ("repeats", "all"):
            rep = a.runs / "repeats_summary.zip"
            sources[rep.name] = sha(rep)
            with ZipFile(rep) as zz:
                check(
                    json.loads(zz.read("row_order.json"))
                    == json.loads(z.read("row_order.json"))
                    and json.loads(zz.read("settings.json"))["files"] == cfg["files"],
                    "Repeat input mismatch",
                )
                for seed in (101, 202, 303):
                    tag = f"split_{seed}"
                    m = verify_index(zz, tag, cp, mapping.compound_id)
                    check(
                        np.array_equal(m.scaffold, mapping.scaffold),
                        "Repeat structures differ",
                    )
                    x = analyze(
                        d,
                        m,
                        sims,
                        flags,
                        zz,
                        a.runs,
                        tag,
                        False,
                        CUTS,
                        a.reps,
                        out / tag,
                    )
                    records.append(x.assign(run=tag))
    joint = pd.concat(records, ignore_index=True)
    joint["study_name"] = joint.study.map(LABELS)
    joint.to_csv(out / "all_comparisons.csv", index=False, float_format="%.12g")
    meta = dict(
        task=a.task,
        created=datetime.now().isoformat(),
        code=sha(Path(__file__)),
        archives=sources,
        rdkit=rdBase.rdkitVersion,
        numpy=np.__version__,
        pandas=pd.__version__,
        python=sys.version,
        fingerprint="Morgan radius 2, 2048 bits, chiral primary, achiral descriptive",
        cutoffs=CUTS,
        seed=314,
        reps=a.reps,
        inputs=cfg["files"],
        conditions="strict fits; no retraining",
        checks="row order, partition hash, strict counts, prediction SHA256, reference scores and first-hit sums passed",
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    try:
        from matplotlib.figure import Figure

        for folder in out.iterdir():
            if not folder.is_dir() or not (folder / "study_compounds.csv").exists():
                continue
            draw(folder, Figure)
    except Exception as exc:
        log("Optional plots unavailable. All numerical tables are saved.", repr(exc))
    dest = out / ("tanimoto_" + a.task + "_summary.zip")
    with ZipFile(dest.with_suffix(".partial"), "w", ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.suffix in (".csv", ".json", ".pdf"):
                z.write(p, p.relative_to(out).as_posix())
    dest.with_suffix(".partial").replace(dest)
    (out / "COMPLETE").write_text("Verified\n", encoding="utf8")
    log("Complete. Share only", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=["check", "run", "repeats", "all"], default="check"
    )
    parser.add_argument("--merged", type=Path, default=AF / "prepare/03_merged")
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument(
        "--out", type=Path, help="New folder only. Default is timestamped."
    )
    parser.add_argument("--reps", type=int, default=1000)
    args = parser.parse_args()
    check(args.reps > 0, "Use a positive number of bootstrap resamples")
    run(args)

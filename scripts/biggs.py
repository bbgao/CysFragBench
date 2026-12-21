"""Step 3. Freeze matched development models, then evaluate measured Biggs candidates."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gc
import time
from types import SimpleNamespace

import cys_core as c
import extract_biggs as ex
import numpy as np
import pandas as pd
from lightgbm import Booster
from rdkit import Chem
from sklearn.preprocessing import OneHotEncoder

ROOT = Path("inputs/biggs")
MODES = ["fragment", "window", "window_esm"]
ARMS = [x + "__" + y for x in c.CHEM for y in MODES]
PRIMARY = "physchem16__window_esm"
CHECK = c.check


def download(folder):
    import requests

    folder.mkdir(parents=True, exist_ok=True)
    for label, name in ex.PRIDE.items():
        url = "https://ftp.pride.ebi.ac.uk/pride/data/archive/2024/11/PXD054127/" + name
        size = ex.PRIDE_BYTES[label]
        path = folder / name
        if path.exists():
            CHECK(
                path.stat().st_size == size,
                f"Existing {path} has unexpected size. Inspect it first.",
            )
            c.log("Already present", path)
            continue
        tmp = path.with_suffix(".csv.part")
        for attempt in range(5):
            start = tmp.stat().st_size if tmp.exists() else 0
            CHECK(start <= size, "Oversize partial file")
            if start == size:
                break
            try:
                with requests.get(
                    url,
                    headers={"Range": f"bytes={start}-", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(30, 180),
                ) as r:
                    r.raise_for_status()
                    if r.status_code == 206:
                        CHECK(
                            r.headers.get("Content-Range", "").startswith(
                                f"bytes {start}-"
                            ),
                            "Wrong range",
                        )
                    else:
                        CHECK(r.status_code == 200, "Unexpected download response")
                        start = 0
                    with tmp.open("ab" if start else "wb") as f:
                        for i, block in enumerate(r.iter_content(2**20)):
                            f.write(block)
                            if i % 64 == 0:
                                c.log(name, f"{100 * f.tell() / size:.1f}%")
                if tmp.stat().st_size == size:
                    break
            except requests.RequestException as err:
                c.log(err)
                time.sleep(3)
        CHECK(
            tmp.exists() and tmp.stat().st_size == size,
            f"Incomplete {name}. Retry download.",
        )
        pd.read_csv(tmp, nrows=1, usecols=ex.PEPTIDE_COLS + ex.QC_COLS)
        tmp.replace(path)


def plan(a):
    b = c.receipt(a)
    return dict(
        step1=c.digest(a.step1 / "manifest.json"),
        alignment=b["alignment"],
        seed=b["reference_config"]["seed"],
        arms=ARMS,
        jobs=a.jobs,
        primary=PRIMARY,
        endpoint="y_strict",
        panel="known_pair_disjoint",
        metric="Success@5",
        minimum_candidates=25,
        bootstrap_seed=a.seed,
        bootstrap_draws=a.reps,
        low=b["reference_config"]["low"],
        high=b["reference_config"]["high"],
        radius=b["reference_config"]["radius"],
        esm=b["esm_sha256"],
        inputs=b["input_sha256"],
        code=c.digest(Path(__file__)),
        core=c.digest(Path(c.__file__)),
        versions={k: c.metadata.version(k) for k in b["versions"]},
    )


def freeze(a):
    # This function does not load external files, compounds or outcomes.
    out = a.models
    out.mkdir(parents=True, exist_ok=True)
    settings = plan(a)
    pp = out / "plan.json"
    if pp.exists():
        CHECK(
            c.js(pp) == settings,
            "Different fit settings. Use original settings or fresh --models.",
        )
    else:
        CHECK(not any(out.iterdir()), "Use a fresh --models folder")
        c.save(pp, settings)
    if (out / "FROZEN.json").exists():
        verify(a)
        c.log("All models already frozen")
        return
    CHECK(c.digest(a.esm) == settings["esm"], "Wrong ESM embedding cache")
    b, st, comp, blocks, d, folds = c.rebuild(a, out)
    CHECK(
        set(d.study_id.unique()) <= {"Gygi2021", "Gygi2024", "CysLENS_2026"},
        "Unexpected training study",
    )
    spec = c.load_sites(st, a, esm_only=True)
    CHECK(
        all(b["site_cache"][k] == v for k, v in spec.items()),
        "ESM specification mismatch",
    )
    CHECK((a.high, a.low) == (4.0, 1.2), "Unexpected training endpoint")
    prior = d.loc[d.y.eq(1)].groupby("site_id", observed=True).compound_id.nunique()
    c.table(prior.rename("prior").reset_index(), out / "known_sites.csv")
    enc = c.fit_context(d)
    c.save(
        out / "categories.json", {k: list(v) for k, v in zip(c.CATS, enc.categories_)}
    )
    c.save(
        out / "cohort.json",
        dict(
            train_rows=len(d),
            train_hits=int(d.y.sum()),
            known_sites=len(prior),
            study_counts=d.study_id.value_counts().to_dict(),
            esm=spec,
        ),
    )
    # Only features of sites with development positives are needed for this use case.
    ix = st.sites.index.get_indexer(prior.index)
    np.savez_compressed(
        out / "known_features.npz",
        ids=np.asarray(prior.index, dtype=str),
        esm=st.blocks["esm"][ix].toarray(),
        window=st.blocks["window"][ix].toarray(),
    )
    train = d[["chem_row", "site_row", "y", *c.CATS, *c.NUM]].copy()
    del d, folds
    gc.collect()
    files = [
        "plan.json",
        "categories.json",
        "known_features.npz",
        "known_sites.csv",
        "cohort.json",
    ]
    for i, name in enumerate(ARMS, 1):
        chem, st.mode = name.split("__")
        model = out / (name + ".txt")
        rec = out / (name + ".json")
        files.extend([model.name, rec.name])
        if rec.exists():
            info = c.js(rec)
            CHECK(
                info["arm"] == name
                and info["plan"] == c.digest(pp)
                and c.digest(model) == info["sha256"],
                "Corrupt checkpoint",
            )
            c.log("Reusing frozen fit", name)
            continue
        c.log(f"Fit {i}/{len(ARMS)}", name)
        x = c.train_matrix(st, blocks[chem], train, enc)
        clf = c.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            reg_lambda=1.0,
            n_jobs=a.jobs,
            verbosity=-1,
            random_state=settings["seed"],
            deterministic=True,
            force_col_wise=True,
        )

        def progress(env):
            if (env.iteration + 1) % 25 == 0:
                c.log("Tree", env.iteration + 1, "of", env.end_iteration)

        clf.fit(x, train.y, callbacks=[progress])
        tmp = model.with_suffix(".tmp")
        clf.booster_.save_model(str(tmp))
        tmp.replace(model)
        sample = x[: min(len(train), 1024)]
        CHECK(
            np.allclose(
                clf.booster_.predict(sample, num_threads=a.jobs),
                Booster(model_file=str(model)).predict(sample, num_threads=a.jobs),
                atol=1e-12,
                rtol=0,
            ),
            "Model reload mismatch",
        )
        c.save(
            rec,
            dict(
                arm=name, plan=c.digest(pp), sha256=c.digest(model), columns=x.shape[1]
            ),
        )
        del x, clf, sample
        gc.collect()
    c.save(out / "FROZEN.json", {file: c.digest(out / file) for file in files})
    c.log("All six models frozen", out)


def verify(a):
    CHECK((a.models / "FROZEN.json").exists(), "Run --task fit first.")
    for name, sha in c.js(a.models / "FROZEN.json").items():
        CHECK(c.digest(a.models / name) == sha, "Changed frozen file " + name)
    cfg = c.js(a.models / "plan.json")
    CHECK(
        cfg["code"] == c.digest(Path(__file__))
        and cfg["core"] == c.digest(Path(c.__file__)),
        "Analysis code changed",
    )
    CHECK(cfg["arms"] == ARMS and cfg["primary"] == PRIMARY, "Unexpected plan")
    for p in (
        a.fasta,
        a.merged / "compounds.csv",
        a.merged / "ml_condition_training.csv.gz",
    ):
        CHECK(cfg["inputs"][p.name] == c.digest(p), "Changed " + str(p))
    for k, v in cfg["versions"].items():
        CHECK(c.metadata.version(k) == v, "Restore frozen environment for " + k)
    return cfg


def chemkeys(smiles):
    m = Chem.MolFromSmiles(smiles)
    CHECK(m is not None and m.GetNumAtoms() > 0, "Invalid structure")
    return (
        Chem.MolToSmiles(m, True),
        Chem.MolToSmiles(m, False),
        c.MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        or "__acyclic__",
    )


def molecules(data):
    x = pd.read_csv(data / "biggs_compounds.csv", keep_default_na=False)
    from compound_map import verify_map

    verify_map(x)
    expected = set(pd.read_csv(data / "compound_map_template.csv").compound_number)
    CHECK(
        len(x) == len(expected) == 80 and set(x.compound_number) == expected,
        "Check compound map",
    )
    x[["canonical_isomeric_smiles", "graph", "scaffold"]] = [
        chemkeys(s) for s in x.smiles
    ]
    x["compound_id"] = x.compound_number
    CHECK(
        x.canonical_isomeric_smiles.is_unique,
        "Duplicated compound structure in external library",
    )
    return x


def overlap(a, chem, t):
    # Conservative universe before development thresholds and sequence filtering.
    m = pd.read_csv(a.merged / "compounds.csv", keep_default_na=False)
    m = m[m.structure_valid.astype(str).str.lower().eq("true")].copy()
    m[["iso", "graph", "scaffold"]] = [chemkeys(s) for s in m.canonical_isomeric_smiles]
    for name, col in [
        ("canonical_isomeric_smiles", "iso"),
        ("graph", "graph"),
        ("scaffold", "scaffold"),
    ]:
        t["seen_" + col] = t[name].isin(m[col])
    rel = m[m.graph.isin(chem.graph)].set_index("compound_id")
    ids = set(t.site_id)
    exact = set()
    graphs = set()
    if not rel.empty:
        for j, g in enumerate(
            pd.read_csv(
                a.merged / "ml_condition_training.csv.gz",
                usecols=["site_id", "compound_id"],
                chunksize=400000,
            )
        ):
            if j % 10 == 0:
                c.log("Overlap audit", j * 400000)
            q = g.loc[
                g.site_id.isin(ids) & g.compound_id.isin(rel.index)
            ].drop_duplicates()
            exact.update(zip(q.site_id, q.compound_id.map(rel.iso)))
            graphs.update(zip(q.site_id, q.compound_id.map(rel.graph)))
    t["seen_pair"] = [p in exact for p in zip(t.site_id, t.canonical_isomeric_smiles)]
    t["seen_site_graph"] = [p in graphs for p in zip(t.site_id, t.graph)]
    CHECK((~t.seen_pair | t.seen_site_graph).all(), "Inconsistent overlap")
    return t


def candidates(a, cfg, prior, chem, out):
    data = a.data
    rec = c.js(data / "extraction_manifest.json")
    CHECK(rec["allow_partial"] is False, "Partial extraction is ineligible")
    for line, name in ex.PRIDE.items():
        CHECK(
            rec["counts"].get(line + ":pride_fragments") == 80
            and rec["counts"].get(line + ":selected_measurements", 0) > 0,
            "Need complete PRIDE extraction for both cell lines",
        )
    src = data / "measured_pairs.csv.gz"
    if "measured_sha256" in rec:
        CHECK(rec["measured_sha256"] == c.digest(src), "External measurements changed")
    cols = [
        "cell_line",
        "compound_number",
        "site_id",
        "accession",
        "position_1based",
        "peptide",
        "site_ok",
        "assay_system",
        "concentration_uM",
        "incubation_min",
        "competition_ratio",
        "neglog_pvalue",
        "reported_hit",
        "y_strict",
        "y_paper_threshold",
    ]
    parts = []
    seen = {k: 0 for k in ex.PRIDE}
    for g in pd.read_csv(src, usecols=cols, chunksize=100000):
        CHECK(
            set(g.cell_line) <= set(ex.PRIDE)
            and g.concentration_uM.eq(50).all()
            and g.incubation_min.eq(60).all()
            and g.assay_system.eq("lysate").all(),
            "External assay mismatch",
        )
        CHECK(g.compound_number.isin(chem.compound_number).all(), "Unknown fragment ID")
        for line, n in g.cell_line.value_counts().items():
            seen[line] += int(n)
        q = g[
            g.site_ok.astype(str).str.lower().eq("true") & g.site_id.isin(prior.index)
        ].copy()
        if len(q):
            parts.append(q)
    CHECK(
        all(
            n == rec["counts"][line + ":selected_measurements"]
            for line, n in seen.items()
        ),
        "Incomplete measurements",
    )
    CHECK(parts, "No known sites in Biggs")
    t = pd.concat(parts, ignore_index=True)
    CHECK(not t.duplicated(ex.KEY).any(), "Duplicate site and compound in a cell line")
    for label in ["y_strict", "y_paper_threshold"]:
        CHECK(t[label].dropna().isin([0, 1]).all(), "Invalid endpoint")
        CHECK(
            not (
                t[label].eq(0)
                & (
                    t.competition_ratio.gt(1.2)
                    | t.reported_hit.astype(str).str.lower().eq("true")
                )
            ).any(),
            "Invalid low-competition measurement",
        )
    seqs = c.fasta(a.fasta)
    keys = ["site_id", "accession", "position_1based", "peptide"]
    ann = t[keys].drop_duplicates().copy().assign(protein_sequence="", motif="")
    ann["validation"] = [
        c.validate(r, seqs.get(r.accession, ""), cfg["radius"])[0]
        for r in ann.itertuples()
    ]
    c.table(ann[keys + ["validation"]], out / "mapping.csv.gz")
    t = t.merge(
        ann.loc[ann.validation == "valid", keys], on=keys, validate="many_to_one"
    )
    CHECK(len(t) > 0, "No reference-validated sites with development hits")
    t["protein"] = t.accession.str.replace(r"-\d+$", "", regex=True)
    t["prior"] = t.site_id.map(prior)
    t = t.merge(
        chem[
            [
                "compound_number",
                "compound_id",
                "canonical_isomeric_smiles",
                "graph",
                "scaffold",
                "stereo_unspecified",
            ]
        ],
        on="compound_number",
        validate="many_to_one",
    )
    return overlap(a, chem, t)


def predict(a, chem, t):
    with np.load(a.models / "known_features.npz", allow_pickle=False) as f:
        sites = pd.Index(f["ids"])
        blocks = {k: c.sparse.csr_matrix(f[k]) for k in ["window", "esm"]}
    info, raw = c.chemistry(chem)
    blocks["warhead"] = raw["warhead"]
    frags = c.features(chem, info, raw)
    store = SimpleNamespace(blocks=blocks)
    t["site_row"] = sites.get_indexer(t.site_id)
    t["chem_row"] = info.index.get_indexer(t.compound_id)
    CHECK(t.site_row.min() >= 0 and t.chem_row.min() >= 0, "Missing feature row")
    cats = c.js(a.models / "categories.json")
    enc = OneHotEncoder(
        handle_unknown="ignore", dtype=np.float32, categories=[cats[k] for k in c.CATS]
    )
    enc.fit(pd.DataFrame([{k: cats[k][0] for k in c.CATS}]))
    for k in c.CATS:
        t["unseen_" + k] = ~t[k].isin(cats[k])
    for name in ARMS:
        key, store.mode = name.split("__")
        c.log("Scoring", name, len(t))
        model = Booster(model_file=str(a.models / (name + ".txt")))
        t[name] = np.concatenate(
            [
                model.predict(
                    c.batch_matrix(store, frags[key], t.iloc[i : i + 20000], enc),
                    num_threads=a.jobs,
                )
                for i in range(0, len(t), 20000)
            ]
        )
        CHECK(np.isfinite(t[name]).all(), "Invalid score")
    return t


def rankings(g, label):
    # Keep zero-hit groups. Only the mixed-label groups contribute within-site AP.
    values = []
    for (cell, site), r in g.groupby(["cell_line", "site_id"], sort=False):
        y = r[label].to_numpy(dtype=int)
        h = int(y.sum())
        n = len(r)
        row = dict(
            cell_line=cell,
            site_id=site,
            protein=r.protein.iat[0],
            n=n,
            hits=h,
            prior=r.prior.iat[0],
        )
        for name in ARMS + ["random"]:
            if name == "random":
                ap, ends, hits = np.nan, np.array([n]), np.array([h])
            elif h:
                ap, ends, hits = c.rank(y, r[name].to_numpy())
            else:
                ap, ends, hits = np.nan, np.array([n]), np.array([0])
            row[name + "_ap"] = ap
            for k in (5, 10):
                if n >= k:
                    total, success = c.top(ends, hits, k)
                    row[f"{name}_s{k}"] = success
                    row[f"{name}_p{k}"] = total / k
        values.append(row)
    return pd.DataFrame(values)


def paired(r, meta, reps, seed):
    if r.empty:
        return []
    proteins, levels = pd.factorize(r.protein, sort=True)
    m = len(levels)
    y = r[[k + "_s5" for k in ARMS + ["random"]]].to_numpy()
    sums = np.zeros((m, y.shape[1]))
    np.add.at(sums, proteins, y)
    rng = np.random.default_rng(seed)
    count = np.bincount(proteins)
    out = []
    for start in range(0, reps, 100):
        w = rng.multinomial(m, np.full(m, 1 / m), size=min(reps - start, 100))
        out.append((w @ sums) / (w @ count)[:, None])
    draws = np.vstack(out)
    result = []
    for i, j in [(0, 2), (0, 1), (1, 2), (3, 5), (3, 4), (4, 5), (2, 5), (6, 2)]:
        delta = draws[:, j] - draws[:, i]
        lo, hi = (
            np.quantile(delta, [0.025, 0.975])
            if m > 1 and r.hits.gt(0).any()
            else [np.nan, np.nan]
        )
        result.append(
            dict(
                **meta,
                groups=len(r),
                proteins=m,
                hit_groups=int(r.hits.gt(0).sum()),
                baseline=(ARMS + ["random"])[i],
                candidate=ARMS[j],
                delta_pp=100 * (y[:, j] - y[:, i]).mean(),
                low_pp=100 * lo,
                high_pp=100 * hi,
            )
        )
    return result


def summarize(t, cfg, out):
    slices = {
        "known_pair_disjoint": ~t.seen_pair,
        "known_site_graph_disjoint": ~t.seen_site_graph,
        "known_all": t.prior.ge(1),
        "new_compound": ~t.seen_iso,
        "new_connectivity": ~t.seen_graph,
        "new_scaffold": ~t.seen_scaffold,
        "ge5_pair_disjoint": t.prior.ge(5) & ~t.seen_pair,
    }
    rows, stats, changes, availability = [], [], [], []
    for name, mask in slices.items():
        for label in ["y_strict", "y_paper_threshold"]:
            g = t.loc[mask & t[label].notna()]
            r = rankings(g, label)
            for cell in ["ALL", *ex.PRIDE]:
                sub = g if cell == "ALL" else g[g.cell_line.eq(cell)]
                v = r if cell == "ALL" or r.empty else r[r.cell_line.eq(cell)]
                meta = dict(subset=name, endpoint=label, cell_line=cell)
                availability.append(
                    dict(
                        **meta,
                        rows=len(sub),
                        hits=int(sub[label].sum()),
                        sites=sub.site_id.nunique(),
                        compounds=sub.compound_id.nunique(),
                        groups=len(v),
                        eligible25=int((v.n >= 25).sum()) if len(v) else 0,
                    )
                )
                if sub.empty:
                    continue
                for k in ARMS:
                    stats.append(
                        dict(
                            **meta,
                            arm=k,
                            **c.metrics(sub[label].astype(int), sub[k].to_numpy()),
                        )
                    )
                for minimum in (25, 5):
                    panel = v[v.n >= minimum]
                    if panel.empty:
                        continue
                    info = dict(**meta, min_candidates=minimum)
                    if minimum == 25:
                        changes.extend(
                            paired(
                                panel,
                                info,
                                cfg["bootstrap_draws"],
                                cfg["bootstrap_seed"],
                            )
                        )
                    for k in [5, 10] if minimum == 25 else [5]:
                        for arm in ARMS + ["random"]:
                            prec = panel[f"{arm}_p{k}"].mean()
                            base = panel[f"random_p{k}"].mean()
                            rows.append(
                                dict(
                                    **info,
                                    K=k,
                                    arm=arm,
                                    groups=len(panel),
                                    sites=panel.site_id.nunique(),
                                    proteins=panel.protein.nunique(),
                                    hit_groups=int(panel.hits.gt(0).sum()),
                                    mixed_groups=int(
                                        (
                                            (panel.hits > 0) & (panel.hits < panel.n)
                                        ).sum()
                                    ),
                                    mean_AP=panel[arm + "_ap"].mean(),
                                    success=panel[f"{arm}_s{k}"].mean(),
                                    precision=prec,
                                    EF=prec / base if base > 0 else np.nan,
                                )
                            )
    c.table(availability, out / "availability.csv")
    c.table(rows, out / "topK.csv")
    c.table(stats, out / "global_metrics.csv")
    c.table(changes, out / "paired_success5.csv")
    q = pd.DataFrame(rows)
    selected = (
        q
        if q.empty
        else q[
            (q.subset == cfg["panel"])
            & (q.endpoint == cfg["endpoint"])
            & (q.min_candidates == 25)
            & (q.K == 5)
        ]
    )
    if selected.empty:
        selected = pd.DataFrame(
            columns=[
                "subset",
                "cell_line",
                "arm",
                "groups",
                "hit_groups",
                "success",
                "precision",
            ]
        )
        c.log(
            "No eligible primary groups. See availability.csv. Do not substitute another primary endpoint."
        )
    else:
        print(
            selected[
                ["cell_line", "arm", "groups", "hit_groups", "success", "precision"]
            ]
            .round(5)
            .to_string(index=False)
        )
        if not selected.hit_groups.any():
            c.log("No primary hits. Ranking discrimination cannot be established.")
    c.table(selected, out / "primary.csv")


def score(a):
    cfg = verify(a)
    out = ex.fresh(a.out)
    prior = pd.read_csv(a.models / "known_sites.csv").set_index("site_id").prior
    chem = molecules(a.data)
    t = candidates(a, cfg, prior, chem, out)
    t = predict(a, chem, t)
    c.table(t, out / "external_scores.csv.gz")
    cols = [
        "seen_pair",
        "seen_site_graph",
        "seen_iso",
        "seen_graph",
        "seen_scaffold",
        "unseen_cell_line",
        "unseen_assay_system",
    ]
    c.table(
        t.groupby("cell_line")
        .agg(rows=("site_id", "size"), **{k: (k, "sum") for k in cols})
        .reset_index(),
        out / "overlap.csv",
    )
    summarize(t, cfg, out)
    c.save(
        out / "validation.json",
        dict(
            plan=cfg,
            model_hashes=c.js(a.models / "FROZEN.json"),
            extraction=c.js(a.data / "extraction_manifest.json"),
            compound_map=c.digest(a.data / "biggs_compounds.csv"),
            source=c.digest(a.data / "measured_pairs.csv.gz"),
            scored_rows=len(t),
        ),
    )
    c.finish(
        out,
        "biggs_summary",
        [
            "primary.csv",
            "topK.csv",
            "paired_success5.csv",
            "global_metrics.csv",
            "availability.csv",
            "overlap.csv",
            "validation.json",
            "mapping.csv.gz",
        ],
    )


def main(a):
    CHECK(a.jobs >= 1, "Choose a positive job count")
    if a.task == "download":
        return download(a.pride_dir)
    if a.task == "extract":
        return ex.extract(a.root, a.data, a.pride_dir)
    if a.task == "fit":
        return freeze(a)
    if a.task == "score":
        return score(a)
    c.receipt(a)
    for file in [
        a.fasta,
        a.esm,
        a.merged / "compounds.csv",
        a.merged / "ml_condition_training.csv.gz",
        a.root / ex.HITS,
        a.root / ex.SOURCE,
        *[a.pride_dir / n for n in ex.PRIDE.values()],
        a.data / "measured_pairs.csv.gz",
        a.models / "FROZEN.json",
    ]:
        c.log("Found" if file.is_file() else "Missing", file)
    c.log(
        "The fit step only needs the development files. Extraction needs the two workbooks and both PRIDE tables."
    )


if __name__ == "__main__":
    p = c.parser()
    p.add_argument(
        "--task",
        choices=["check", "fit", "download", "extract", "score"],
        default="check",
    )
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--pride-dir", type=Path, default=ROOT / "PRIDE")
    p.add_argument("--models", type=Path, default=c.PROJECT / "frozen_known_v1")
    p.add_argument("--data", type=Path, default=c.PROJECT / "biggs_measured_v2")
    p.add_argument("--out", type=Path, default=c.PROJECT / "biggs_known_v1")
    main(p.parse_args())

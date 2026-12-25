"""Optional matched refits. Each outer fold writes a resumable group-level checkpoint."""

import gc, hashlib, json, os
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
import lightgbm as lgb
import revision_core as c
import revision_data as data
from audit import log, check, sha, HERE, ranking_report
from audit import success, AFHASH


def cluster_mapping(fps, counts, seed=314):
    # Butina uses DISTANCE. A distance of 0.4 corresponds to Tanimoto of 0.6.
    dist = []
    for i in range(1, len(fps)):
        dist.extend(
            DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i], returnDistance=True)
        )
    groups = Butina.ClusterData(dist, len(fps), 0.40, isDistData=True, reordering=True)
    cluster = np.full(len(fps), -1, dtype=int)
    for k, v in enumerate(groups):
        cluster[list(v)] = k
    check((cluster >= 0).all(), "Unassigned compounds")
    sizes = pd.Series(counts).groupby(cluster).sum()
    mapping = data.assign(sizes, 5, seed, True)
    fold = np.array([mapping[k] for k in cluster])
    maximum = np.array(
        [
            np.max(
                DataStructs.BulkTanimotoSimilarity(
                    x, [f for j, f in enumerate(fps) if fold[i] != fold[j]]
                )
            )
            for i, x in enumerate(fps)
        ]
    )
    return cluster, fold, maximum


def derange(store, tr, seed):
    # Keep one vector per site across screens. Blocks use the exact training-study
    # membership signature plus the pooled distinct prior-hit stratum. No test labels.
    present = tr[["site_row", "study_id"]].drop_duplicates().copy()
    present["study_id"] = present.study_id.astype(str)
    sig = present.groupby("site_row", observed=True).study_id.agg(
        lambda x: "|".join(sorted(x))
    )
    prior = tr[tr.y == 1].groupby("site_row", observed=True).chem_row.nunique()
    index = np.arange(len(store.sites))
    blocks = pd.DataFrame(
        {
            "studies": sig.reindex(index, fill_value=""),
            "tier": np.digitize(prior.reindex(index, fill_value=0), [1, 2, 5]),
        }
    )
    perm = index.copy()
    rng = np.random.default_rng(seed)
    for ids in blocks.groupby(["studies", "tier"]).indices.values():
        if len(ids) > 1:
            x = rng.permutation(ids)
            while np.any(x == ids):
                x = rng.permutation(ids)
            perm[ids] = x
    check(np.array_equal(np.sort(perm), index), "Bad permutation")
    return perm


def evaluate(pred, b):
    result = b[c.KEY + ["protein", "y"]].copy()
    for arm, scores in pred.items():
        check(len(scores) == len(b) and np.isfinite(scores).all(), "Prediction issue")
        result[arm] = scores
    rows = []
    for key, g in result.groupby(c.KEY, observed=True, sort=False):
        y = g.y.to_numpy()
        rows.append(
            dict(
                zip(c.KEY, key),
                protein=g.protein.iloc[0],
                n=len(y),
                hits=int(y.sum()),
                **{k: success(y, g[k].to_numpy()) for k in pred},
            )
        )
    return pd.DataFrame(rows)


def holdout(train, test):
    prior = train.loc[train.y == 1, "site_row"].unique()
    b = test.loc[test.site_row.isin(prior)]
    b = b.loc[b.groupby(c.KEY, observed=True).y.transform("size") >= 25].reset_index(
        drop=True
    )
    check(len(b) > 0, "No qualifying groups")
    return b


def rank_rows(tr, seed):
    # Drop only queries with no discordant pairs. Randomize initial tie order.
    g = tr.groupby(c.KEY, observed=True)
    v = g.y.transform("sum")
    sub = tr.loc[(v > 0) & (v < g.y.transform("size"))].sample(
        frac=1, random_state=seed
    )
    codes = sub.groupby(c.KEY, observed=True, sort=False).ngroup().to_numpy()
    groups = np.bincount(codes)
    check(
        len(groups) > 0 and groups.max() <= 10000 and groups.sum() == len(sub),
        "Bad rank queries",
    )
    return sub.iloc[np.argsort(codes, kind="stable")], groups


def linear(store, frag, tr, te, enc, seed):
    # Additive L2 logistic baseline. Use one scaler fitted only on training data.
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        random_state=seed,
        learning_rate="constant",
        eta0=0.001,
        average=True,
    )
    scale = StandardScaler(with_mean=False)
    block = 100000

    def X(t):
        return c.batch_matrix(store, frag, t, enc)

    for i in range(0, len(tr), block):
        scale.partial_fit(X(tr.iloc[i : i + block]))
    rng = np.random.default_rng(seed)
    for epoch in range(3):
        order = rng.permutation(len(tr))
        for i in range(0, len(tr), block):
            v = tr.iloc[order[i : i + block]]
            model.partial_fit(
                scale.transform(X(v)), v.y.to_numpy(), classes=np.array([0, 1])
            )
        log("SGD epoch", epoch + 1)
    # Drop the constant site/context term at prediction to avoid numerical tie breaking.
    n = frag.shape[1] + store.blocks["warhead"].shape[1]
    return np.concatenate(
        [
            scale.transform(X(te.iloc[i : i + block]))[:, :n] @ model.coef_[0, :n]
            for i in range(0, len(te), block)
        ]
    )


def fit(store, frag, tr, te, arm, method, seed, jobs, trees, params=(31, 30, 1.0)):
    modes = {
        "D": ("context",),
        "F": ("context",),
        "FW": ("window", "context"),
        "DW": ("window", "context"),
        "DWE": ("window", "context", "esm"),
        "DWEA": ("window", "context", "esm", "af"),
        "CAT": ("context",),
        "ALT": ("window", "context", "alt"),
        "SHUFFLE": ("sw", "context", "se"),
    }
    store.mode = modes[arm]
    enc = c.fit_context(tr)
    if method == "linear":
        return linear(store, frag, tr, te, enc, seed)
    if method == "binary" and arm != "CAT" and params == (31, 30, 1.0):
        store.trees = trees
        return c.predict(store, frag, tr, te, seed, jobs)
    rank = method == "rank"
    kwargs = {}
    if rank:
        tr, kwargs["group"] = rank_rows(tr, seed)
    x = c.train_matrix(store, frag, tr, enc)
    if arm == "CAT":

        def append_id(x0, b):
            return sparse.hstack(
                [x0, sparse.csr_matrix((b.site_row.to_numpy(np.float32) + 1)[:, None])],
                format="csr",
            )

        x = append_id(x, tr)
        kwargs["categorical_feature"] = [x.shape[1] - 1]
    leaves, minimum, l2 = params
    kw = dict(
        n_estimators=trees,
        learning_rate=0.05,
        num_leaves=leaves,
        min_child_samples=minimum,
        reg_lambda=l2,
        n_jobs=jobs,
        verbosity=-1,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
    )
    model = (
        lgb.LGBMRanker(
            objective="lambdarank",
            lambdarank_truncation_level=8,
            label_gain=[0, 1],
            **kw,
        )
        if rank
        else lgb.LGBMClassifier(**kw)
    )

    def progress(env):
        if (env.iteration + 1) % 25 == 0:
            log("Tree", env.iteration + 1, "of", trees)

    model.fit(x, tr.y, callbacks=[progress], **kwargs)
    del x
    gc.collect()
    pred = []
    for i in range(0, len(te), 20000):
        z = te.iloc[i : i + 20000]
        m = c.batch_matrix(store, frag, z, enc)
        pred.append(
            model.booster_.predict(
                append_id(m, z) if arm == "CAT" else m, num_threads=jobs
            )
        )
    return np.concatenate(pred)


def designs(task):
    if task == "grid":
        return [
            (f"split_{s}", seed, "binary", ["D", "DWE"])
            for s in [101, 202, 303]
            for seed in [701, 702]
        ]
    if task == "butina":
        return [("butina", 314, "binary", ["D", "DWE"])]
    if task == "cr2":
        return [("reference", 314, "binary", ["D", "DWE"])]
    if task == "controls":
        return [("reference", 314, "binary", ["D", "DWE", "CAT", "SHUFFLE", "ALT"])]
    return [("reference", 314, task, ["D", "DWE", "DW", "F", "FW", "DWEA"])]


def run_models(a, out):
    a.out = out
    a.radius = 10
    a.trees = 300
    a.preview = False
    a.high = 2 if a.task == "cr2" else 4
    for path in [
        a.fasta,
        a.esm,
        *[
            a.merged / n
            for n in [
                "compounds.csv",
                "ml_condition_training.csv.gz",
                "site_annotations.csv.gz",
            ]
        ],
    ]:
        target = (
            data.EXPECTED["esm_sha256"]
            if path == a.esm
            else data.EXPECTED["input_sha256"]["uniprotkb_proteome_UP000005640_AND_revi_2026_11_23_with_isoforms.fasta" if path == a.fasta else path.name]
        )
        check(sha(path) == target, "Input differs from original study " + str(path))
    store, D = data.features(a)
    d = data.read_measured(a, store)
    if a.high == 2:
        check(d.y.sum() == 261972 and d.strict.sum() == 28853833, "Wrong CR2 cohort")
    d = (
        d.loc[d.strict]
        .drop(columns=["observation_id", "strict", "compound_id"])
        .reset_index(drop=True)
    )
    check(len(d) > 0 and d.y.nunique() == 2, "Missing labels")
    reg = (
        pd.read_csv(a.merged / "compounds.csv", keep_default_na=False)
        .set_index("compound_id")
        .loc[store.chem.index]
    )
    saved = pd.read_csv(HERE / "folds.csv").melt(
        id_vars=["compound_id", "scaffold"], var_name="run", value_name="fold")
    actual = reg.index.to_frame(index=False)
    actual["actual_scaffold"] = store.chem.scaffold.to_numpy()
    matched = saved.merge(actual, on="compound_id", validate="many_to_one")
    check(matched.groupby("actual_scaffold", dropna=False).scaffold.nunique().max() == 1,
          "Scaffold grouping changed")
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    fps = [
        gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in reg.canonical_isomeric_smiles
    ]
    F = sparse.csr_matrix(np.array(fps, dtype=np.float32))
    check(F.shape == (1226, 2048), "Fingerprint shape")
    if a.task == "controls":
        with np.load(a.esm, allow_pickle=False) as z:
            ix = pd.Index(z["site_ids"]).get_indexer(store.sites.index)
            check(ix.min() >= 0, "Unmapped ESM rows")
            x = z["vectors"][ix].astype(np.float32)
            projection = np.random.default_rng(971).standard_normal(
                (x.shape[1], 64), dtype=np.float32
            ) / np.float32(8)
            store.blocks["alt"] = sparse.csr_matrix(x @ projection)
    if a.task in ["rank", "linear", "tuned"]:
        check(sha(a.af) == AFHASH, "AF cache mismatch")
        with np.load(a.af, allow_pickle=False) as z:
            ix = pd.Index(z["site_ids"]).get_indexer(store.sites.index)
            check(ix.min() >= 0, "AF coverage")
            store.blocks["af"] = sparse.csr_matrix(z["vectors"][ix].astype(np.float32))
    if a.task == "butina":
        # Sort identifiers for a deterministic tie order when constructing clusters.
        order = np.argsort(reg.index.to_numpy())
        counts = np.bincount(d.chem_row, minlength=len(reg))
        cl, folds, sim = cluster_mapping([fps[i] for i in order], counts[order])
        bm = pd.DataFrame(
            dict(
                compound_id=reg.index[order],
                cluster=cl,
                fold=folds,
                max_train_similarity=sim,
            )
        )
        bm.to_csv(out / "butina_membership.csv", index=False)
        check(bm.groupby("cluster").fold.nunique().max() == 1, "Cluster split")
    all_runs = []
    for tag, seed, method, arms in designs(a.task):
        mp = bm if tag == "butina" else saved[saved.run == tag]
        check(
            set(mp.compound_id) == set(reg.index) and mp.compound_id.is_unique,
            "Fold registry mismatch",
        )
        if tag != "butina":
            check(mp.groupby("scaffold").fold.nunique().max() == 1, "Shared scaffold")
        by_chem = mp.set_index("compound_id").loc[reg.index, "fold"].to_numpy()
        folds = by_chem[d.chem_row.to_numpy()]
        check(set(folds) == set(range(5)), "Incomplete folds")
        panels = []
        for f in range(1 if a.pilot else 5):
            tr = d.loc[folds != f]
            te = holdout(tr, d.loc[folds == f])
            if tag == "reference" and a.high == 4:
                check((folds == f).sum() == data.TARGET.at[f, "n"], "Fold size differs")
            if "SHUFFLE" in arms:
                perm = derange(store, tr, 1701 + f)
                store.blocks["sw"] = store.blocks["window"][perm]
                store.blocks["se"] = store.blocks["esm"][perm]
                ids = te.site_row.unique()
                log(
                    "Unchanged test sites in singleton blocks",
                    sum(perm[ids] == ids),
                    "of",
                    len(ids),
                )
                pd.DataFrame({"site_row": ids, "assigned_row": perm[ids]}).to_csv(
                    out / f"shuffle_{f}.csv", index=False
                )
            log(tag, seed, "fold", f, "train", len(tr), "test candidates", len(te))
            scores = {}
            for arm in arms:
                frag = F if arm.startswith("F") else D
                name = f"{tag}_{seed}_{f}_{arm}"
                path = out / (name + ".npy")
                meta = path.with_suffix(".json")
                h = hashlib.sha256(
                    pd.util.hash_pandas_object(
                        te[c.KEY + ["chem_row", "y"]], index=False
                    )
                    .to_numpy()
                    .tobytes()
                ).hexdigest()
                if meta.exists():
                    rec = json.loads(meta.read_text())
                    check(
                        rec["sha"] == sha(path) and rec["order"] == h,
                        "Stale cache " + name,
                    )
                    scores[arm] = np.load(path, allow_pickle=False)
                    log("Reusing", name)
                    continue
                log("Fitting", name)
                params = (31, 30, 1.0)
                rec = {"order": h}
                if method == "tuned":
                    # One scaffold-disjoint inner validation fold among the four training folds.
                    val = (f + 1) % 5
                    inner = d.loc[(folds != f) & (folds != val)]
                    va = holdout(inner, d.loc[folds == val])
                    choices = [params, (63, 15, 2.0)]
                    metric = []
                    for pars in choices:
                        pred = fit(
                            store,
                            frag,
                            inner,
                            va,
                            arm,
                            "binary",
                            seed,
                            a.jobs,
                            a.trees,
                            pars,
                        )
                        metric.append(float(evaluate({"score": pred}, va).score.mean()))
                    params = choices[int(np.argmax(metric))]
                    rec.update(inner=val, success=metric, settings=params)
                scores[arm] = fit(
                    store, frag, tr, te, arm, method, seed, a.jobs, a.trees, params
                )
                with path.with_suffix(".part").open("wb") as handle:
                    np.save(handle, scores[arm], allow_pickle=False)
                os.replace(path.with_suffix(".part"), path)
                rec["sha"] = sha(path)
                meta.with_suffix(".tmp").write_text(json.dumps(rec))
                os.replace(meta.with_suffix(".tmp"), meta)
                gc.collect()
            g = evaluate(scores, te)
            g["fold"] = f
            if tag == "reference" and a.high == 4:
                check(len(g) == data.TARGET.at[f, "groups"], "Group mismatch")
                if method == "binary":
                    for k, col in [
                        ("D", "baseline_success"),
                        ("DWE", "candidate_success"),
                    ]:
                        check(
                            abs(g[k].mean() - data.TARGET.at[f, col]) < 1e-7,
                            "Did not reproduce original " + k,
                        )
            panels.append(g)
            del tr, te, scores
            gc.collect()
        g = pd.concat(panels, ignore_index=True)
        g.to_csv(out / f"{tag}_{seed}_groups_local.csv.gz", index=False)
        pairs = [arms]
        if "FW" in arms:
            pairs.extend([["F", "FW"], ["DW", "DWE"], ["DWE", "DWEA"]])
        if "CAT" in arms:
            pairs.extend([[k, "DWE"] for k in ["CAT", "SHUFFLE", "ALT"]])
        res = pd.concat([ranking_report(g, pp) for pp in pairs], ignore_index=True)
        res["run"] = tag
        res["model_seed"] = seed
        res["pilot"] = a.pilot
        print(res.query("study=='ALL'").to_string(index=False), flush=True)
        all_runs.append(res)
    final = pd.concat(all_runs, ignore_index=True)
    final.to_csv(out / "comparisons.csv", index=False)
    if a.task == "grid" and not a.pilot:
        grid = combine_grid(final)
        grid.to_csv(out / "grid12.csv", index=False)
        print(grid.delta_pp.agg(["mean", "min", "max"]))


def combine_grid(final):
    old = pd.read_csv(HERE / "repeats.csv").query(
        'study=="ALL" and prior=="all" and baseline=="D" and candidate=="DWE"'
    )
    old = old[["split_seed", "model_seed", "delta_pp", "groups"]].copy()
    new = final[final.study == "ALL"].copy()
    new["split_seed"] = new.run.str.split("_").str[-1].astype(int)
    grid = pd.concat([old, new[old.columns]], ignore_index=True)
    check(
        len(grid) == 12
        and not grid.duplicated(["split_seed", "model_seed"]).any()
        and grid.groupby("split_seed")["groups"].nunique().max() == 1,
        "Grid mismatch",
    )
    return grid

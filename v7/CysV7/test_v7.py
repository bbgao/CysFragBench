"""End-to-end test. Creates small invented data in a temporary folder."""

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from types import SimpleNamespace
from itertools import combinations
from zipfile import ZipFile
import revision_core as c
import report7 as r
import worker7 as w


def synthetic(root):
    a = w.args(
        [
            "--root",
            str(root),
            "--task",
            "all",
            "--jobs",
            "1",
            "--repeats",
            "2",
            "--reps",
            "100",
        ]
    )
    a.preview = True
    a.trees = 3
    a.registry = root / "synthetic.csv"
    for p in w.inputs(a):
        p.parent.mkdir(exist_ok=True, parents=True)
    compounds = []
    fold = []
    rows = []
    ann = []
    sites = []
    # Five disjoint scaffolds, two warhead classes per fold. Synthetic
    # repeated chemistry within a family exercises score ties.
    for f in range(5):
        for j in range(60):
            k = f"{f}_{j}"
            smi = ("ClCC(=O)N" if j < 30 else "C=CC(=O)N") + "C1" + "C" * (f + 2) + "1"
            compounds.append((k, smi, k, True))
            fold.append((k, f, f))
    pd.DataFrame(
        compounds,
        columns=[
            "compound_id",
            "canonical_isomeric_smiles",
            "connectivity_id",
            "structure_valid",
        ],
    ).to_csv(a.merged / "compounds.csv", index=False)
    pd.DataFrame(fold, columns=["compound_id", "reference", "scaffold"]).to_csv(
        a.registry, index=False
    )
    with open(a.fasta, "w") as fa:
        for i in range(12):
            acc = "P" + str(i)
            site = acc + ":11"
            sites.append(site)
            fa.write(">" + acc + "\n" + "A" * 10 + "C" + c.AA[i // 2] * 10 + "\n")
            for study in ["A", "B"]:
                ann.append((site, acc, 11, study, "", "", ""))
                for j, (k, *_) in enumerate(compounds):
                    ratio = 1.2
                    if j % 60 in [i, 30 + i] and i != 11:
                        ratio = 4
                    elif j % 60 in [12, 13, 44]:
                        ratio = 2
                    elif j % 60 == 46:
                        ratio = 1.9
                    rows.append(
                        (
                            str(len(rows)),
                            study,
                            study,
                            k,
                            site,
                            "line",
                            "lysate",
                            50,
                            60,
                            ratio,
                        )
                    )
    pd.DataFrame(
        ann,
        columns=[
            "site_id",
            "accession",
            "position_1based",
            "condition_id",
            "motif",
            "protein_sequence",
            "peptide",
        ],
    ).to_csv(a.merged / "site_annotations.csv.gz", index=False)
    pd.DataFrame(rows, columns=c.KEYS + ["competition_ratio"]).to_csv(
        a.merged / "ml_condition_training.csv.gz", index=False
    )
    np.savez(
        a.esm,
        site_ids=sites,
        vectors=np.random.default_rng(32).normal(size=(12, 80)),
        checkpoint="toy",
        layer=33,
        fasta_sha256=c.digest(a.fasta),
    )
    return a


def tests():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0])
    assert np.isclose(
        r.top(y, np.ones(8)),
        np.mean([y[list(ix)].any() for ix in combinations(range(8), 5)]),
    )
    assert np.isclose(
        r.top(np.array([0, 0, 0, 0, 1, 0]), np.array([2, 2, 2, 2, 1, 1])), 0.5
    )
    t = pd.DataFrame(
        dict(
            site_row=[0, 1, 2],
            study_id=["A", "A", "B"],
            y=[1, 1, 1],
            chem_row=[0, 1, 2],
        )
    )
    s = SimpleNamespace(
        sites=list(range(3)),
        blocks={
            "window": sparse.csr_matrix([[1], [1], [2]]),
            "esm": sparse.eye(3, format="csr"),
        },
    )
    perm, code = w.shuffle_map(s, t, 314)
    assert perm.tolist() == [1, 0, 2] and code.tolist() == [4, 4, 1]
    # Destroy one informative series and compare against a complete reranking.
    rng = np.random.default_rng(5)
    u = pd.DataFrame(
        dict(
            study_id="A",
            site_id=np.repeat(["P:1", "Q:1", "R:1"], 40),
            fold=0,
            condition_id="A",
            protein=np.repeat(["P", "Q", "R"], 40),
            prior=1,
            strict=True,
            chem_row=np.tile(np.arange(40), 3),
            y=rng.binomial(1, 0.12, 120),
            series=np.tile(np.arange(40) % 5, 3),
            D=rng.integers(0, 7, 120),
            DWE=rng.integers(0, 7, 120),
        )
    )
    u = r.select(u)
    g = r.grouped(u, ["D", "DWE"])
    rows, _ = r.series(u, g, "III", 100)
    for q in rows:
        z = r.grouped(r.select(u[u.series != q["series"]]), ["D", "DWE"])
        assert np.isclose(q["after_pp"], 100 * (z.DWE - z.D).mean())
    with tempfile.TemporaryDirectory() as td:
        a = synthetic(Path(td))
        a.task = "check"
        w.run(a)
        a.task = "pilot"
        w.run(a)
        a.task = "all"
        w.run(a)
        t = pd.read_csv(a.out / "local/threshold_III.csv.gz")
        assert (
            len(t) == 110
            and t.n.eq(60).all()
            and t.hits.eq(2).all()
            and t.hits2.eq(5).all()
        )
        assert (t.B_DWE >= t.A_DWE).all() and (t.D_DWE >= t.C_DWE).all()
        assert t.prior.eq(8).all()
        assert pd.read_csv(a.out / "local/measured_I.csv.gz").n.eq(56).all()
        q = a.out / "reports/shuffle/retention.csv"
        assert pd.read_csv(q).query("criterion=='both_same'").affected_groups.sum() == 0
        assert pd.read_csv(a.out / "reports/warhead/paired.csv").warhead.nunique() == 2
        assert len(pd.read_csv(a.out / "reports/series/deletions.csv")) == 30
        with ZipFile(a.out / "v7_summary.zip") as z:
            assert z.testzip() is None and not any("local/" in x for x in z.namelist())
        from read_results import show

        show(a.out / "v7_summary.zip")
        a.task = "measured"
        w.run(a)
        bad = w.path(a, 0, "D")
        bad.write_bytes(b"invalid")
        try:
            w.valid(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted corrupted checkpoint")
    print(
        "PASS: synthetic checks, real LightGBM fits, both panels, threshold, controls, series, cache and ZIP."
    )


if __name__ == "__main__":
    tests()

"""Three-study extraction. Run python pipeline.py --help. No network calls."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from cyslens.extract_cyslens import accession, file_hash, parse_ratios, table_chunks

OBS = [
    "observation_id",
    "study_id",
    "condition_id",
    "site_id",
    "source_fragment_id",
    "compound_id",
    "competition_ratio",
    "log2_cr",
    "measurement_status",
    "raw_value",
    "reported_cv",
    "cap_flag",
    "source_file",
    "source_sheet",
    "source_row",
    "source_column",
    "cell_line",
    "assay_system",
    "concentration_uM",
    "incubation_min",
    "measurement_level",
    "site_eligible",
    "structure_valid",
    "pair_group_id",
    "paper_hit",
    "harmonized_hit_ge4",
    "strict_label",
    "ml_eligible",
]
SITE = [
    "study_id",
    "condition_id",
    "site_id",
    "accession",
    "position_1based",
    "position_0based",
    "gene_symbol",
    "peptide",
    "motif",
    "protein_sequence",
    "sequence_validation",
    "source_site_key",
    "source_row",
    "site_eligible",
]


def sid(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[
        :24
    ]


def newdir(p):
    p = Path(p)
    if p.exists() and any(p.iterdir()):
        raise ValueError(f"Output is not empty: {p}; choose a new directory.")
    p.mkdir(parents=True, exist_ok=True)
    return p


class Writer:
    def __init__(self, p, cols):
        self.f = gzip.open(p, "wt", encoding="utf-8", newline="")
        self.cols = cols
        self.n = 0
        csv.writer(self.f).writerow(cols)

    def write(self, d):
        d.reindex(columns=self.cols).to_csv(self.f, index=False, header=False)
        self.n += len(d)

    def close(self):
        self.f.close()


def sheet(path, required):
    w = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        matches = []
        for s in w:
            for row in s.iter_rows(max_row=30, values_only=True):
                if required <= {str(x).strip() for x in row if x is not None}:
                    matches.append(s.title)
                    break
        if len(matches) != 1:
            raise ValueError(
                f"{path}: expected one sheet with {required}, got {matches}"
            )
        return matches[0]
    finally:
        w.close()


def readsmall(path, required):
    return pd.concat(
        table_chunks(path, sheet(path, required), 0, required, 10000), ignore_index=True
    ).fillna("")


def chemistry(f):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    f = f.copy()
    records = []
    bits = []
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    for r in f.to_dict("records"):
        mol = (
            Chem.MolFromSmiles(str(r["smiles_original"]))
            if r["smiles_original"]
            else None
        )
        valid = mol is not None and mol.GetNumAtoms() > 0
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True) if valid else ""
        r.update(
            structure_valid=valid,
            canonical_isomeric_smiles=canonical,
            compound_id=("mol:" + sid(canonical))
            if valid
            else r["study_id"] + ":" + r["source_fragment_id"],
            connectivity_id=("conn:" + sid(Chem.MolToSmiles(mol, isomericSmiles=False)))
            if valid
            else "",
            inchikey=Chem.MolToInchiKey(mol) if valid else "",
        )
        arr = np.zeros(2048, dtype=np.uint8)
        if valid:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
            r.update(
                MW=Descriptors.MolWt(mol),
                logP=Descriptors.MolLogP(mol),
                TPSA=Descriptors.TPSA(mol),
                HBD=Descriptors.NumHDonors(mol),
                HBA=Descriptors.NumHAcceptors(mol),
            )
        records.append(r)
        bits.append(arr)
    return pd.DataFrame(records), np.array(bits)


def savefrags(f, out):
    if f.source_fragment_id.duplicated().any():
        raise ValueError("Duplicate fragment IDs")
    f, b = chemistry(f)
    f.to_csv(out / "fragments.csv", index=False)
    np.savez_compressed(
        out / "fragment_morgan_chiral.npz",
        compound_id=f.compound_id.to_numpy(dtype=str),
        source_fragment_id=f.source_fragment_id.to_numpy(dtype=str),
        fingerprints=b,
        valid=f.structure_valid.to_numpy(dtype=bool),
    )
    return f


def make_sites(d, study, condition, start, year):
    ac = "Uniprot ID" if year == 2021 else "uniprot"
    pos = "Site Position" if year == 2021 else "site_position"
    a = d[ac].map(accession)
    p = pd.to_numeric(d[pos], errors="coerce")
    ok = (
        p.notna()
        & np.isfinite(p)
        & (p >= 1)
        & (p % 1 == 0)
        & a.str.fullmatch(r"[A-Za-z0-9]+(?:-\d+)?")
    )
    pp = p.where(ok).astype("Int64")
    x = pd.DataFrame(
        {
            "study_id": study,
            "condition_id": condition,
            "accession": a,
            "position_1based": pp,
            "position_0based": pp - 1,
            "site_id": a + ":" + pp.astype("string"),
            "gene_symbol": d["Gene Symbol" if year == 2021 else "gene_symbol"],
            "peptide": d["Peptide Sequence" if year == 2021 else "sequence"],
            "motif": d["motif"] if year == 2024 else "",
            "protein_sequence": "",
            "sequence_validation": "not_available",
            "source_site_key": d["Gene + Site" if year == 2021 else "key"],
            "source_row": np.arange(start, start + len(d)),
            "site_eligible": ok,
        }
    )
    x.loc[~ok, "site_id"] = [
        f"{study}:invalid:{condition}:{i}" for i in x.loc[~ok, "source_row"]
    ]
    # A central-C source motif is useful but is not full sequence validation.
    if year == 2024:
        bad = x.motif.map(
            lambda m: (
                bool(str(m))
                and (len(str(m)) % 2 != 1 or str(m)[len(str(m)) // 2] != "C")
            )
        )
        x.loc[bad, "site_eligible"] = False
        x.loc[bad, "sequence_validation"] = "motif_center_not_C"
    return x


def enrich(x, lookup, study):
    for col in ["compound_id", "structure_valid", "pair_group_id"]:
        x[col] = x.source_fragment_id.map(lookup[col])
    if x.compound_id.isna().any():
        raise ValueError("Unmapped fragment; refusing to guess a chemical identity")
    cr = pd.to_numeric(x.competition_ratio, errors="coerce")
    x["log2_cr"] = np.log2(cr.where(cr > 0))
    x["paper_hit"] = pd.Series(pd.NA, index=x.index, dtype="Int8")
    good = x.measurement_status.eq("valid")
    hit = (
        (cr >= 4)
        if study == "Gygi2021"
        else ((cr > 2) if study == "Gygi2024" else (cr >= 1.5))
    )
    x.loc[good, "paper_hit"] = hit[good].astype("int8")
    x["harmonized_hit_ge4"] = pd.Series(pd.NA, index=x.index, dtype="Int8")
    x.loc[good, "harmonized_hit_ge4"] = (cr[good] >= 4).astype("int8")
    x["strict_label"] = pd.Series(pd.NA, index=x.index, dtype="Int8")
    x.loc[good & cr.le(1.2), "strict_label"] = 0
    x.loc[good & cr.ge(4), "strict_label"] = 1
    x["ml_eligible"] = (
        good & x.site_eligible.astype(bool) & x.structure_valid.astype(bool)
    )
    x["observation_id"] = [
        sid(study, c, r, col)
        for c, r, col in zip(x.condition_id, x.source_row, x.source_column)
    ]
    return x


def extract(year, cfg, out):
    out = newdir(out)
    study = f"Gygi{year}"
    files = cfg[str(year)]
    if year == 2021:
        f = readsmall(files["table5"], {"Compound", "SMILES"})
        f = f.rename(
            columns={"Compound": "source_fragment_id", "SMILES": "smiles_original"}
        )
        runs = [
            (files[f"table{n}"], cell)
            for n, cell in [(6, "HCT116"), (7, "HEK293T"), (8, "PaTu-8988T")]
        ]
    else:
        f = readsmall(files["tableS2"], {"Compound Name", "SMILES"})
        f = f.rename(
            columns={"Compound Name": "source_fragment_id", "SMILES": "smiles_original"}
        )
        runs = [(files["tableS2"], "HEK293T")]
    f["source_fragment_id"] = f.source_fragment_id.str.strip().str.upper()
    f["study_id"] = study
    f["pair_group_id"] = ""
    f = savefrags(f, out)
    lookup = f.set_index("source_fragment_id")
    ow = Writer(out / "observations.csv.gz", OBS)
    sw = Writer(out / "sites.csv.gz", SITE)
    report = {
        "study": study,
        "status": "running",
        "inputs": {
            str(files.get("table5", files.get("tableS2"))): file_hash(
                files.get("table5", files.get("tableS2"))
            )
        },
        "screens": [],
        "ratio_direction": "DMSO/compound",
        "replicate_note": "Input matrices contain reported ratios, not individual biological replicate columns. CV is not a replicate.",
    }
    try:
        for path, cell in runs:
            system = "live_cell" if year == 2021 else "lysate"
            dose = 25 if year == 2021 else 50
            duration = 120 if year == 2021 else 60
            condition = f"{study}|{cell}|{system}|{dose}uM|{duration}min"
            req = (
                {"Uniprot ID", "Site Position"}
                if year == 2021
                else {"uniprot", "site_position", "sequence"}
            )
            sh = sheet(path, req)
            report["inputs"][str(path)] = file_hash(path)
            cv = {}
            cvsh = None
            if year == 2021:
                w = openpyxl.load_workbook(path, read_only=True, data_only=True)
                cvnames = [s for s in w.sheetnames if "bio. rep cv" in s.lower()]
                w.close()
                if len(cvnames) > 1:
                    raise ValueError("Ambiguous CV worksheets")
                if cvnames:
                    cvsh = cvnames[0]
                    for chunk in table_chunks(path, cvsh, 0, {"Gene + Site"}, 500):
                        for r in chunk.to_dict("records"):
                            key = str(r.pop("Gene + Site")).strip()
                            if key in cv:
                                raise ValueError("Duplicate CV gene/site key")
                            cv[key] = r
            n = 0
            seen = set()
            counts = Counter()
            mapping = []
            cv_matches = 0
            for d in table_chunks(path, sh, 0, req, 250):
                d = d.reset_index(drop=True).fillna("")
                # Strictly recognize all non-annotation columns to avoid silently losing compounds.
                annotations = (
                    {
                        "Uniprot ID",
                        "Gene Symbol",
                        "Peptide Sequence",
                        "Site Position",
                        "Gene + Site",
                    }
                    if year == 2021
                    else {
                        "protein_id",
                        "gene_symbol",
                        "uniprot",
                        "prot_description",
                        "site_position",
                        "key",
                        "motif",
                        "max_score",
                        "sequence",
                    }
                )
                cols = [c for c in d if c not in annotations]
                cm = {}
                for c in cols:
                    m = (
                        re.fullmatch(r"(CL\d+|AC\d+)", c, re.I)
                        if year == 2021
                        else re.fullmatch(r"c\d+_\d+[nc]?_([a-z]+\d+)_cr", c, re.I)
                    )
                    if not m:
                        raise ValueError(f"Unrecognized measurement column: {c}")
                    cm[c] = m.group(1).upper()
                if set(cm.values()) - set(lookup.index):
                    raise ValueError("Ratio columns missing from compound sheet")
                if len(set(cm.values())) != len(cm):
                    raise ValueError(
                        "Repeated compound columns: need explicit replicate metadata"
                    )
                s = make_sites(d, study, condition, n + 2, year)
                keys = s.site_id.tolist()
                if len(set(keys)) != len(keys) or seen.intersection(keys):
                    raise ValueError(
                        "Duplicate sites in one screen; resolve peptide evidence before collapsing"
                    )
                seen.update(keys)
                sw.write(s)
                cv_matches += sum(str(k).strip() in cv for k in s.source_site_key)
                for col, fid in cm.items():
                    values, status = parse_ratios(d[col])
                    counts.update(status)
                    x = s[["site_id", "source_row", "site_eligible"]].copy()
                    x["study_id"] = study
                    x["condition_id"] = condition
                    x["source_fragment_id"] = fid
                    x["competition_ratio"] = values
                    x["measurement_status"] = status
                    x["raw_value"] = d[col]
                    x["reported_cv"] = [
                        cv.get(str(k).strip(), {}).get(fid, "")
                        for k in s.source_site_key
                    ]
                    x["cap_flag"] = (
                        np.where(
                            values.ge(20), "at_or_above_documented_cap", "uncapped"
                        )
                        if year == 2021
                        else "not_reported"
                    )
                    x["source_file"] = Path(path).name
                    x["source_sheet"] = sh
                    x["source_column"] = col
                    x["cell_line"] = cell
                    x["assay_system"] = system
                    x["concentration_uM"] = dose
                    x["incubation_min"] = duration
                    x["measurement_level"] = (
                        "reported_summary_replicates_unavailable"
                        if year == 2021
                        else "reported_ratio"
                    )
                    ow.write(enrich(x, lookup, study))
                n += len(d)
                if not mapping:
                    mapping = [
                        {
                            "source_sheet": sh,
                            "source_column": c,
                            "source_fragment_id": fid,
                        }
                        for c, fid in cm.items()
                    ]
                print(f"{study} {cell}: {n:,} sites", flush=True)
            pd.DataFrame(mapping).to_csv(
                out / f"column_mapping_{cell}.csv", index=False
            )
            report["screens"].append(
                {
                    "cell": cell,
                    "sites": n,
                    "measurement_columns": len(mapping),
                    "counts": dict(counts),
                    "cv_sheet": cvsh,
                    "cv_site_matches": cv_matches,
                    "cv_site_unmatched": n - cv_matches if cvsh else None,
                }
            )
        report["status"] = "completed"
    finally:
        ow.close()
        sw.close()
        report["observations"] = ow.n
        (out / "run_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )


def import_cyslens(directory, out):
    """Adapt ALL measured interactions, not threshold-filtered ml_training.csv."""
    out = newdir(out)
    directory = Path(directory)
    report = json.loads((directory / "run_report.json").read_text())
    if report.get("status") != "completed":
        raise ValueError("CysLENS extraction not completed")
    f = pd.read_csv(directory / "fragments.csv", keep_default_na=False).rename(
        columns={"fragment_id": "source_fragment_id"}
    )
    mapping = pd.read_csv(directory / "column_mapping_audit.csv", keep_default_na=False)
    missing = sorted(set(mapping.fragment_id) - set(f.source_fragment_id))
    if missing:
        placeholders = pd.DataFrame(
            {"source_fragment_id": missing, "smiles_original": "", "pair_group_id": ""}
        )
        f = pd.concat([f, placeholders], ignore_index=True).fillna("")
    f["study_id"] = "CysLENS_2026"
    f = savefrags(f, out)
    lookup = f.set_index("source_fragment_id")
    cond = "CysLENS_2026|A375|lysate|25uM|60min"
    s = pd.read_csv(directory / "sites.csv.gz", keep_default_na=False)
    s["study_id"] = "CysLENS_2026"
    s["condition_id"] = cond
    s["source_row"] = s.source_record_number
    s["site_eligible"] = s.site_ml_eligible.astype(str).str.lower().eq("true")
    s["source_site_key"] = s.site_id
    s["gene_symbol"] = s.get("Gene", "")
    s["peptide"] = s.get("sequence", "")
    s["motif"] = s.get("Motif", "")
    sw = Writer(out / "sites.csv.gz", SITE)
    sw.write(s)
    sw.close()
    eligible = s.set_index("site_id").site_eligible
    ow = Writer(out / "observations.csv.gz", OBS)
    try:
        for x in pd.read_csv(
            directory / "interactions.csv.gz", chunksize=100000, keep_default_na=False
        ):
            x = x.rename(
                columns={
                    "fragment_id": "source_fragment_id",
                    "source_record_number": "source_row",
                    "source_ratio_column": "source_column",
                }
            )
            x["condition_id"] = cond
            x["site_eligible"] = x.site_id.map(eligible).fillna(False)
            x["measurement_status"] = "valid"
            x["raw_value"] = x.competition_ratio
            x["reported_cv"] = ""
            x["cap_flag"] = "not_reported"
            x["source_file"] = "CysLENS_Table3"
            x["source_sheet"] = "Table3"
            x["cell_line"] = "A375"
            x["assay_system"] = "lysate"
            x["measurement_level"] = "single_primary_screen"
            ow.write(enrich(x, lookup, "CysLENS_2026"))
    finally:
        ow.close()
    # Original per-site/per-compound missingness counts and invalid values stay available.
    import shutil

    for name in [
        "measurement_audit.csv",
        "invalid_measurements.csv.gz",
    ]:
        if (directory / name).is_file():
            shutil.copy2(directory / name, out / name)
    (out / "run_report.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "observations": ow.n,
                "source_report": report,
                "missingness_note": "Unmeasured CysLENS pairs are absent, never negative; see original site/measurement audits.",
            },
            indent=2,
        )
    )


def merge(inputs, out):
    out = newdir(out)
    inputs = [Path(p) for p in inputs]
    for p in inputs:
        if json.loads((p / "run_report.json").read_text()).get("status") != "completed":
            raise ValueError(f"Incomplete input: {p}")
    f = pd.concat(
        [pd.read_csv(p / "fragments.csv", keep_default_na=False) for p in inputs],
        ignore_index=True,
    )
    if f.duplicated(["study_id", "source_fragment_id"]).any():
        raise ValueError("Same study supplied twice")
    f.to_csv(out / "compound_aliases.csv", index=False)
    f.drop_duplicates("compound_id").to_csv(out / "compounds.csv", index=False)
    overlap = f.groupby("compound_id").agg(
        studies=("study_id", lambda s: ";".join(sorted(set(s)))),
        n_studies=("study_id", "nunique"),
        aliases=("source_fragment_id", lambda s: ";".join(s)),
    )
    overlap[overlap.n_studies > 1].to_csv(out / "compound_overlap.csv")
    sites = pd.concat(
        [pd.read_csv(p / "sites.csv.gz", keep_default_na=False) for p in inputs],
        ignore_index=True,
    )
    sites.to_csv(out / "site_annotations.csv.gz", index=False)
    sites[
        ["site_id", "accession", "position_1based", "position_0based"]
    ].drop_duplicates().to_csv(out / "sites.csv.gz", index=False)
    # Disk-backed index supports tens of millions of pairs without loading observations in RAM.
    db = sqlite3.connect(out / "merge_index.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE counts (condition TEXT, site TEXT, compound TEXT, n INTEGER, PRIMARY KEY(condition,site,compound)) WITHOUT ROWID"
    )
    ow = Writer(out / "observations.csv.gz", OBS)
    try:
        for p in inputs:
            for x in pd.read_csv(
                p / "observations.csv.gz", chunksize=100000, keep_default_na=False
            ):
                ow.write(x)
                g = x.groupby(["condition_id", "site_id", "compound_id"]).size()
                db.executemany(
                    "INSERT INTO counts VALUES (?,?,?,?) ON CONFLICT(condition,site,compound) DO UPDATE SET n=n+excluded.n",
                    [(a, b, c, int(n)) for (a, b, c), n in g.items()],
                )
                db.commit()
        ow.close()
        duplicates = pd.read_sql_query("SELECT * FROM counts WHERE n>1", db)
        duplicates.to_csv(out / "duplicate_condition_pairs.csv", index=False)
        bad = set(zip(duplicates.condition, duplicates.site, duplicates.compound))
        traincols = OBS + ["pair_group", "protein_group", "chemical_connectivity_group"]
        tw = Writer(out / "ml_condition_training.csv.gz", traincols)
        connectivity = (
            f.drop_duplicates("compound_id").set_index("compound_id").connectivity_id
        )
        ac = sites.drop_duplicates("site_id").set_index("site_id").accession
        for x in pd.read_csv(
            out / "observations.csv.gz", chunksize=100000, keep_default_na=False
        ):
            ok = x.ml_eligible.astype(str).str.lower().eq("true")
            ok &= pd.Series(
                [k not in bad for k in zip(x.condition_id, x.site_id, x.compound_id)],
                index=x.index,
            )
            x = x.loc[ok].copy()
            x["pair_group"] = x.site_id + "|" + x.compound_id
            x["protein_group"] = x.site_id.map(ac).str.replace(r"-\d+$", "", regex=True)
            x["chemical_connectivity_group"] = x.compound_id.map(connectivity)
            tw.write(x)
        ntrain = tw.n
        tw.close()
        (out / "run_report.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "observations": ow.n,
                    "training_rows": ntrain,
                    "duplicate_condition_pairs_excluded": len(bad),
                    "inputs": list(map(str, inputs)),
                    "aggregation": "Reported outcomes retained. No inferred replicates or cross-condition averaging.",
                },
                indent=2,
            )
        )
    finally:
        ow.close()
        db.close()
    for suffix in ["", "-wal", "-shm"]:
        (out / ("merge_index.sqlite" + suffix)).unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["2021", "2024", "merge", "all"])
    p.add_argument("--config", default="config.json")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    root = Path(cfg["output_root"])
    if a.part in ["2021", "all"]:
        extract(2021, cfg, root / "01_2021")
    if a.part in ["2024", "all"]:
        extract(2024, cfg, root / "02_2024")
    if a.part in ["merge", "all"]:
        inputs = [root / "01_2021", root / "02_2024"]
        c = cfg.get("cyslens", {})
        if c.get("extracted_dir"):
            import_cyslens(c["extracted_dir"], root / "03_cyslens_standardized")
            inputs.append(root / "03_cyslens_standardized")
        elif c.get("table2") and c.get("table3"):
            from cyslens.extract_cyslens import parser, run

            args = parser().parse_args(
                [
                    "--table2",
                    c["table2"],
                    "--table3",
                    c["table3"],
                    "--out",
                    str(root / "cyslens_original"),
                    "--sheet2",
                    c.get("sheet2", "table2"),
                    "--sheet3",
                    c.get("sheet3", "table3"),
                    "--chem-features",
                ]
            )
            run(args)
            import_cyslens(root / "cyslens_original", root / "03_cyslens_standardized")
            inputs.append(root / "03_cyslens_standardized")
        else:
            raise ValueError(
                "Set cyslens.extracted_dir OR cyslens.table2 and table3 in config.json before merging."
            )
        merge(inputs, root / "03_merged")


if __name__ == "__main__":
    main()

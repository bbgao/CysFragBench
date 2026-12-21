"""Extract reported hits and measured Biggs 2025 primary-screen labels."""

import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

HITS = "41467_2024_55057_MOESM3_ESM.xlsx"
SOURCE = "41467_2024_55057_MOESM6_ESM.xlsx"
SHEET = "Fig 2b-g, 3a-d, Supp Fig 6"
PRIDE = {
    "HEK293T": "ELB00105_peptide_intensities.csv",
    "Jurkat": "ELB00106_peptide_intensities.csv",
}
PRIDE_BYTES = {"HEK293T": 1863472939, "Jurkat": 1802747543}
KEY = ["cell_line", "compound_number", "site_id"]
PEPTIDE_COLS = [
    "uniprot_id",
    "peptide_ptm_location",
    "modified_peptide_sequence",
    "gene",
    "cell_line",
    "compound_number",
    "compound_concentration_uM",
    "compound_treatment_time_h",
    "log2_meanCR",
    "neglog_pvalue",
]
QC_COLS = [
    "unique_peptide",
    "stripped_peptide_sequence",
    "filters_failed",
    "DMSO_0uM_mean",
    "DMSO_0uM_cv",
    "DMSO_0uM_real_count",
    "DMSO_0uM_total_replicates",
    "allcompounds_allconcentrations_real_count",
    "real_count",
    "imputation_count",
    "allcompounds_allconcentrations_total_replicates",
    "total_replicates",
]


def fresh(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Use a fresh output folder: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def study_design(path):
    exp = pd.read_excel(path, sheet_name="Experiment_summary")
    exp = exp.loc[exp["PRIDE"].eq("PXD054127")]
    if (
        set(exp["Cell line"]) != set(PRIDE)
        or not exp["Lysate or live cells?"].eq("lysate").all()
    ):
        raise ValueError("Unexpected primary screen metadata")
    d = pd.read_excel(path, sheet_name=SHEET, header=6, usecols=[0, 1, 2]).dropna(
        subset=["Condition", "File_name", "Replicate"]
    )
    parts = d.Condition.str.extract(r"^(HEK293T|Jurkat)_(PP\d+|DMSO)_(50|0)uM_1h$")
    if parts.isna().any().any() or d.File_name.duplicated().any():
        raise ValueError("Invalid sample map")
    d[["cell_line", "compound_number", "concentration_uM"]] = parts
    if not d.concentration_uM.eq(
        d.compound_number.map(lambda x: "0" if x == "DMSO" else "50")
    ).all():
        raise ValueError("Invalid dose")
    d["incubation_min"] = 60
    d["assay_system"] = "lysate"
    pp = d[d.compound_number.ne("DMSO")]
    if not pp.groupby("cell_line").compound_number.nunique().eq(80).all():
        raise ValueError("Expected 80 fragments per cell line")
    return d


def annotate(d):
    d = d.rename(columns={"uniprot_id": "accession", "log2_meanCR": "log2_cr"}).copy()
    d["position_1based"] = d.peptide_ptm_location.str.extract(
        r"^\(C([1-9]\d*)\)$", expand=False
    ).astype("Int64")
    d["peptide"] = d.modified_peptide_sequence.str.replace(
        "[DTB]", "#", regex=False
    ).str.replace(r"\[[^\[\]]+\]", "", regex=True)
    d["site_ok"] = (
        d.accession.str.fullmatch(r"[A-Z0-9]+(?:-[0-9]+)?", na=False)
        & d.position_1based.notna()
        & d.peptide.str.fullmatch("[A-Z]*C#[A-Z]*", na=False)
    )
    d["site_id"] = (
        d.accession.fillna("") + ":" + d.position_1based.astype("string")
    ).where(d.site_ok)
    d["concentration_uM"] = pd.to_numeric(d.compound_concentration_uM)
    d["incubation_min"] = pd.to_numeric(d.compound_treatment_time_h) * 60
    d["assay_system"] = "lysate"
    d["competition_ratio"] = np.exp2(pd.to_numeric(d.log2_cr, errors="coerce"))
    return d


def measured(paths, design, published, out, chunksize, allow_partial):
    """Choose the most abundant control peptide once per site/cell line before labeling."""
    audit = Counter()
    all_keys = set(zip(design.cell_line, design.compound_number))
    trusted = published[published.site_ok].set_index(KEY).index
    for line, path in paths.items():
        seen = set()
        name = path.name
        print(f"Reading {name} and choosing representative peptides", flush=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            temp = Path(tmp) / "candidate.csv.gz"
            best = {}
            for raw in pd.read_csv(
                path,
                usecols=PEPTIDE_COLS + QC_COLS,
                chunksize=chunksize,
                low_memory=False,
            ):
                d = annotate(raw)
                audit[line, "pride_rows"] += len(d)
                if audit[line, "pride_rows"] % (chunksize * 10) == 0:
                    print(f"{line} read {audit[line, 'pride_rows']:,} rows", flush=True)
                d = d[d.compound_number.fillna("").str.fullmatch(r"PP\d+")]
                kk = set(zip(d.cell_line, d.compound_number))
                if not kk <= all_keys or not d.cell_line.eq(line).all():
                    raise ValueError(f"Unexpected study IDs in {name}")
                if (
                    not d.concentration_uM.eq(50).all()
                    or not d.incubation_min.eq(60).all()
                ):
                    raise ValueError(f"Wrong dose/time in {name}")
                seen.update(k[1] for k in kk)
                control = (
                    d.DMSO_0uM_mean.gt(0)
                    & np.isfinite(d.DMSO_0uM_mean)
                    & d.DMSO_0uM_cv.between(0, 40)
                    & (d.DMSO_0uM_real_count == d.DMSO_0uM_total_replicates)
                    & d.DMSO_0uM_total_replicates.eq(16)
                    & (
                        d.allcompounds_allconcentrations_real_count
                        >= 0.90 * d.allcompounds_allconcentrations_total_replicates
                    )
                    & d.allcompounds_allconcentrations_total_replicates.gt(0)
                )
                eligible = d.loc[
                    d.site_ok
                    & control
                    & d.unique_peptide.notna()
                    & d.peptide.str.replace("#", "", regex=False).eq(
                        d.stripped_peptide_sequence
                    )
                ]
                candidates = eligible[
                    ["site_id", "unique_peptide", "DMSO_0uM_mean"]
                ].drop_duplicates()
                for s, p, v in candidates.itertuples(index=False, name=None):
                    pick = (-float(v), p)
                    if s not in best or pick < best[s]:
                        best[s] = pick
                pass_qc = (
                    eligible.filters_failed.fillna("").str.strip().eq("")
                    & eligible.real_count.ge(2)
                    & eligible.imputation_count.eq(0)
                    & np.isfinite(eligible.competition_ratio)
                    & eligible.competition_ratio.gt(0)
                )
                candidates = eligible[pass_qc]
                audit[line, "qc_measurements_before_peptide_selection"] += len(
                    candidates
                )
                if not candidates.empty:
                    exists = temp.exists()
                    candidates.to_csv(
                        temp,
                        index=False,
                        mode="at" if exists else "wt",
                        header=not exists,
                    )
            if len(seen) != 80 and not allow_partial:
                raise ValueError(
                    f"{name}: saw {len(seen)} of 80 fragments. Use the complete PRIDE table."
                )
            audit[line, "pride_fragments"] = len(seen)
            if not temp.exists():
                continue
            chosen = {s: p for s, (_, p) in best.items()}
            # Close the reader and connection before Windows removes the temporary directory.
            with (
                closing(sqlite3.connect(Path(tmp) / "keys.sqlite")) as db,
                db,
                pd.read_csv(temp, chunksize=chunksize, low_memory=False) as reader,
            ):
                db.execute(
                    "CREATE TABLE keys (site TEXT, compound TEXT, PRIMARY KEY(site,compound)) WITHOUT ROWID"
                )
                for d in reader:
                    d = d[d.site_id.map(chosen).eq(d.unique_peptide)].copy()
                    if d.empty:
                        continue
                    try:
                        db.executemany(
                            "INSERT INTO keys VALUES (?,?)",
                            d[["site_id", "compound_number"]].itertuples(
                                index=False, name=None
                            ),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(
                            f"Repeated selected site/fragment measurements in {name}"
                        ) from exc
                    audit[line, "selected_measurements"] += len(d)
                    called = (
                        d.neglog_pvalue.ge(1.3)
                        & np.isfinite(d.neglog_pvalue)
                        & d.log2_cr.ge(1)
                    )
                    known = pd.MultiIndex.from_frame(d[KEY]).isin(trusted)
                    d["reported_hit"] = known
                    d["paper_like_hit"] = called.astype(int)
                    d["y_strict"] = np.where(
                        called & d.log2_cr.ge(2),
                        1,
                        np.where(d.competition_ratio.le(1.2) & ~known, 0, np.nan),
                    )
                    d["y_paper_threshold"] = np.where(
                        called,
                        1,
                        np.where(d.competition_ratio.le(1.2) & ~known, 0, np.nan),
                    )
                    d["source_file"] = name
                    audit[line, "matched_reported_hit"] += int(known.sum())
                    audit[line, "reported_hit_but_reconstructed_not_hit"] += int(
                        (known & ~called).sum()
                    )
                    for label in ["y_strict", "y_paper_threshold"]:
                        for v in (0, 1):
                            audit[line, f"{label}_{v}"] += int(d[label].eq(v).sum())
                    yield d
        print(
            f"{line} complete, {audit[line, 'selected_measurements']:,} measurements retained",
            flush=True,
        )
    measured.audit = {f"{line}:{k}": v for (line, k), v in sorted(audit.items())}


def extract(root, out, pride_dir=None, chunksize=50000, allow_partial=False):
    root, out = Path(root), fresh(out)
    design = study_design(root / SOURCE)
    design.to_csv(out / "sample_design.csv", index=False)
    registry = (
        design[design.compound_number.ne("DMSO")][["compound_number"]]
        .drop_duplicates()
        .sort_values("compound_number")
    )
    print(f"Found {len(registry)} screened compounds", flush=True)
    registry.assign(smiles="", structure_source="").to_csv(
        out / "compound_map_template.csv", index=False
    )
    raw = pd.read_excel(root / HITS, sheet_name="Sheet1", usecols=PEPTIDE_COLS)
    published = annotate(raw)
    published["source_excel_row"] = np.arange(2, len(raw) + 2)
    published["source_file"] = HITS
    published["reported_hit"] = True
    if not (published.log2_cr.ge(1) & published.neglog_pvalue.ge(1.3)).all():
        raise ValueError("Unexpected below-threshold rows in Supplementary Data 1")
    if (
        not pd.MultiIndex.from_frame(published[["cell_line", "compound_number"]])
        .isin(pd.MultiIndex.from_frame(design[["cell_line", "compound_number"]]))
        .all()
    ):
        raise ValueError("Published hit outside the primary screen")
    published.to_csv(out / "reported_hits.csv.gz", index=False)
    files = [root / HITS, root / SOURCE]
    counts = dict(
        hit_rows=len(published),
        single_site_rows=int(published.site_ok.sum()),
        strong_single_site_rows=int(
            (published.site_ok & published.log2_cr.ge(2)).sum()
        ),
        screened_compounds=len(registry),
    )
    for_esm = set()
    if pride_dir:
        paths = {k: Path(pride_dir) / v for k, v in PRIDE.items()}
        if not allow_partial:
            for line, path in paths.items():
                if path.stat().st_size != PRIDE_BYTES[line]:
                    raise ValueError(
                        f"Expected the original complete PRIDE file ({PRIDE_BYTES[line]} bytes): {path}"
                    )
        files.extend(paths.values())
        output = out / "measured_pairs.csv.gz"
        for d in measured(paths, design, published, out, chunksize, allow_partial):
            for_esm.update(
                d[["accession", "position_1based", "site_id"]]
                .drop_duplicates()
                .itertuples(index=False, name=None)
            )
            exists = output.exists()
            d.to_csv(
                output, index=False, mode="at" if exists else "wt", header=not exists
            )
        counts.update(measured.audit)
        if not output.exists():
            raise ValueError("No PRIDE measurements passed QC")
    if not pride_dir:
        for_esm.update(
            published.loc[
                published.site_ok, ["accession", "position_1based", "site_id"]
            ]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
    pd.DataFrame(
        sorted(for_esm), columns=["accession", "position_1based", "site_id"]
    ).to_csv(out / "sites_for_esm.csv", index=False)
    (out / "extraction_manifest.json").write_text(
        json.dumps(
            dict(
                counts=counts,
                measured_sha256=file_hash(output) if pride_dir else None,
                assay="HT-LFQ lysate; HEK293T and Jurkat; 50 uM, 60 min",
                allow_partial=allow_partial,
                files={str(p): file_hash(p) for p in files},
            ),
            indent=2,
        )
    )
    print(json.dumps(counts, indent=2))

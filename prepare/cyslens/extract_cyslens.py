#!/usr/bin/env python3
"""Extract CysLENS 2026 Tables 2/3 into linked site, fragment and assay tables.

No network requests. Original inputs are never modified. See README.md for
scientific definitions, Windows commands, output schemas and ML limitations.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = "CysLENS_2026"
DOI = "10.64898/2026.08.26.747357"
RATIO_RE = re.compile(r"^P\d+_[A-H]\d+(?:_ent)?_ratio$")
MISSING = {"", "na", "n/a", "nan", "null", "none", "<na>", "nd", "n.d.", "#n/a"}
SITE_REQUIRED = {"Uniprot", "Uniprot_sequence", "Cysteine"}
FRAGMENT_REQUIRED = {"Well_rnm_ent", "Smiles"}


def text(x):
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return ""
    return str(x).strip()


def clean_headers(values):
    headers = [text(v) for v in values]
    # Blank trailing cells are harmless; blank internal columns retain unique names.
    while headers and not headers[-1]:
        headers.pop()
    headers = [v or f"__unnamed_{i}" for i, v in enumerate(headers)]
    dup = [v for v, n in Counter(headers).items() if n > 1]
    if dup:
        raise ValueError(f"Duplicate input columns: {dup[:10]}")
    return headers


def table_chunks(path, sheet, header_row, required, chunksize):
    """Yield string/object DataFrames; XLSX is streamed instead of loaded at once."""
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            if sheet in wb.sheetnames:
                ws = wb[sheet]
            elif len(wb.sheetnames) == 1:
                ws = wb[wb.sheetnames[0]]
            else:
                raise ValueError(
                    f"{path.name}: sheet {sheet!r} not found; available: {wb.sheetnames}"
                )
            rows = iter(ws.values)
            headers = None
            for line, row in enumerate(rows, 1):
                if (header_row and line == header_row) or (
                    not header_row and required <= set(map(text, row))
                ):
                    headers = clean_headers(row)
                    break
                if line >= (header_row or 50):
                    break
            if headers is None or not required <= set(headers):
                raise ValueError(
                    f"{path.name}/{ws.title}: cannot locate required headers {required}"
                )
            batch = []
            for row in rows:
                vals = list(row[: len(headers)])
                vals += [None] * (len(headers) - len(vals))
                if not any(text(v) for v in vals):
                    continue
                batch.append(vals)
                if len(batch) >= chunksize:
                    yield pd.DataFrame(batch, columns=headers)
                    batch = []
            if batch:
                yield pd.DataFrame(batch, columns=headers)
        finally:
            wb.close()
    elif any(
        str(path).lower().endswith(s)
        for s in (".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt", ".txt.gz")
    ):
        sep = (
            "\t"
            if any(
                str(path).lower().endswith(s)
                for s in (".tsv", ".tsv.gz", ".txt", ".txt.gz")
            )
            else ","
        )
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        skip = None
        with opener(path, "rt", encoding="utf-8-sig", newline="") as fh:
            for i, row in enumerate(csv.reader(fh, delimiter=sep), 1):
                if (header_row and i == header_row) or (
                    not header_row and required <= set(map(text, row))
                ):
                    headers = clean_headers(row)
                    skip = i - 1
                    break
                if i >= (header_row or 50):
                    break
        if skip is None or not required <= set(headers):
            raise ValueError(
                f"{path.name}: required headers not found: {required}; .txt expects tab-delimited data"
            )
        with pd.read_csv(
            path,
            sep=sep,
            skiprows=skip,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
            chunksize=chunksize,
        ) as reader:
            for df in reader:
                # CSV parser must not silently repair duplicate column names.
                df.columns = clean_headers(headers)
                yield df
    else:
        raise ValueError(
            f"Unsupported file: {path}. Use .xlsx, .csv[.gz], .tsv[.gz], or tab-delimited .txt[.gz]."
        )


class CSVWriter:
    """One gzip stream per output; stable schema, bounded memory."""

    def __init__(self, path, columns):
        self.fh = gzip.open(path, "wt", encoding="utf-8", newline="")
        self.columns = list(columns)
        csv.writer(self.fh).writerow(self.columns)
        self.count = 0

    def write(self, df):
        if not df.empty:
            df.reindex(columns=self.columns).to_csv(self.fh, index=False, header=False)
            self.count += len(df)

    def close(self):
        self.fh.close()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def accession(value):
    value = text(value)
    parts = value.split("|")
    return parts[1] if len(parts) == 3 and parts[0] in {"sp", "tr"} else value


def parse_ratios(series):
    raw = series.map(text)
    missing = raw.str.lower().isin(MISSING)
    numeric = pd.to_numeric(raw.mask(missing), errors="coerce").astype(float)
    status = pd.Series("valid", index=series.index, dtype=object)
    status[missing] = "missing"
    status[~missing & numeric.isna()] = "not_numeric"
    status[numeric.notna() & ~np.isfinite(numeric)] = "nonfinite"
    status[numeric.notna() & np.isfinite(numeric) & (numeric <= 0)] = "nonpositive"
    return numeric.where(status == "valid"), status


def fragment_table(df):
    df = df.copy().fillna("")
    df["fragment_id"] = df["Well_rnm_ent"].map(text)
    if df["fragment_id"].eq("").any():
        raise ValueError("Table 2 contains an empty Well_rnm_ent.")
    if df["fragment_id"].duplicated().any():
        raise ValueError(
            "Table 2 has duplicate Well_rnm_ent values; resolve before joining."
        )
    if not df["fragment_id"].str.fullmatch(r"P\d+_[A-H]\d+(?:_ent)?").all():
        raise ValueError(
            "Unrecognized Well_rnm_ent format. Do not guess a compound mapping."
        )
    df["Cpd"] = STUDY + ":" + df["fragment_id"]
    df["smiles_original"] = df["Smiles"].map(text)
    df["structure_available"] = df["smiles_original"].ne("")
    df["pair_group_id"] = df["fragment_id"].str.replace(r"_ent$", "", regex=True)
    # Keep all original fields including physical plate wells and stock concentration.
    if "paired_library_id" not in df:
        df["paired_library_id"] = ""
    df["paired_library_id"] = df["paired_library_id"].map(text)
    df["pair_mapping_status"] = "not_provided"
    lookup = df.set_index("fragment_id")["paired_library_id"].to_dict()
    for i, row in df.iterrows():
        partner = row["paired_library_id"]
        if partner:
            if partner == row["fragment_id"]:
                raise ValueError(f"Self-pair in Table 2: {partner}")
            if partner not in lookup:
                df.at[i, "pair_mapping_status"] = "partner_absent"
            elif lookup[partner] != row["fragment_id"]:
                raise ValueError(
                    f"Nonreciprocal pair mapping: {row['fragment_id']} / {partner}"
                )
            elif re.sub(r"_ent$", "", partner) != row["pair_group_id"]:
                raise ValueError(
                    f"Pair ID base mismatch: {row['fragment_id']} / {partner}"
                )
            else:
                df.at[i, "pair_mapping_status"] = "verified_reciprocal"
    return df


def add_chemistry(fragments, output):
    """Optional exact molecular identity + chiral Morgan features; no desalt/tautomer collapse."""
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import Descriptors, rdFingerprintGenerator
    except ImportError as e:
        raise RuntimeError(
            "For --chem-features, install RDKit: python -m pip install rdkit"
        ) from e
    f = fragments.copy()
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    bits = np.zeros((len(f), 2048), dtype=np.uint8)
    features = []
    for j, (_, row) in enumerate(f.iterrows()):
        smi = row["smiles_original"]
        mol = Chem.MolFromSmiles(smi) if smi else None
        valid = mol is not None and mol.GetNumAtoms() > 0
        f.loc[j, "structure_valid"] = valid
        entry = {"Cpd": row["Cpd"], "structure_valid": valid}
        if valid:
            f.loc[j, "canonical_isomeric_smiles"] = Chem.MolToSmiles(
                mol, isomericSmiles=True
            )
            f.loc[j, "inchikey"] = Chem.MolToInchiKey(mol)
            f.loc[j, "connectivity_smiles"] = Chem.MolToSmiles(
                mol, isomericSmiles=False
            )
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), bits[j])
            entry.update(
                MW=Descriptors.MolWt(mol),
                logP=Descriptors.MolLogP(mol),
                TPSA=Descriptors.TPSA(mol),
                HBD=Descriptors.NumHDonors(mol),
                HBA=Descriptors.NumHAcceptors(mol),
                RotBonds=Descriptors.NumRotatableBonds(mol),
            )
        features.append(entry)
    np.savez_compressed(
        output / "fragment_morgan_chiral.npz",
        Cpd=f["Cpd"].to_numpy(dtype=str),
        fingerprints=bits,
        valid=f["structure_valid"].to_numpy(dtype=bool),
    )
    pd.DataFrame(features).to_csv(output / "fragment_descriptors.csv", index=False)
    return f


def site_table(df, row_start, flank):
    """Retain source annotations; validate exact accession/1-based cysteine against source sequence."""
    result = df[[c for c in df if not RATIO_RE.fullmatch(c)]].copy().fillna("")
    result["source_record_number"] = np.arange(row_start, row_start + len(df))
    result["accession"] = df["Uniprot"].map(accession)
    pos = pd.to_numeric(df["Cysteine"], errors="coerce")
    valid_pos = pos.notna() & np.isfinite(pos) & (pos >= 1) & (pos % 1 == 0)
    result["position_1based"] = pos.where(valid_pos).astype("Int64")
    result["position_0based"] = result["position_1based"] - 1
    result["site_id"] = (
        result["accession"] + ":" + result["position_1based"].astype("string")
    )
    result["ActiveSite"] = (
        result["accession"] + "_" + result["position_0based"].astype("string")
    )
    result["protein_sequence"] = df["Uniprot_sequence"].map(
        lambda x: re.sub(r"\s+", "", text(x)).upper()
    )
    statuses, windows, motif_checks = [], [], []
    for _, row in result.iterrows():
        seq, p, ac = row["protein_sequence"], row["position_1based"], row["accession"]
        status, window, motif_check = "valid", "", "not_available"
        if not ac or any(x in ac for x in (";", ",", "|", " ")):
            status = "invalid_accession"
        elif pd.isna(p):
            status = "invalid_position"
        elif not seq:
            status = "missing_sequence"
        elif not re.fullmatch(r"[A-Z]+\*?", seq):
            status = "invalid_sequence_characters"
        elif p > len(seq):
            status = "position_out_of_range"
        elif seq[int(p) - 1] != "C":
            status = "position_is_not_cysteine"
        if status == "valid":
            center = int(p) - 1
            window = "".join(
                seq[k] if 0 <= k < len(seq) else "X"
                for k in range(center - flank, center + flank + 1)
            )
            motif = text(row.get("Motif", "")).upper()
            if motif and len(motif) % 2:
                m = len(motif) // 2
                expected = "".join(
                    seq[k] if 0 <= k < len(seq) else "X"
                    for k in range(center - m, center + m + 1)
                )
                motif_check = (
                    "match"
                    if motif.replace("_", "X").replace("-", "X") == expected
                    else "mismatch"
                )
        statuses.append(status)
        windows.append(window)
        motif_checks.append(motif_check)
    result["sequence_validation"] = statuses
    result["sequence_window"] = windows
    result["motif_check"] = motif_checks
    # Failed residues remain in outputs/audit; never enter the training export.
    result["site_ml_eligible"] = result["sequence_validation"].eq("valid") & result[
        "motif_check"
    ].ne("mismatch")
    return result


def run(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(
            f"Output directory is not empty: {out}. Choose a new directory to avoid stale or overwritten files."
        )
    if args.chunk_sites < 1 or args.flank < 0:
        raise ValueError("Invalid chunk size or flank length")
    out.mkdir(parents=True, exist_ok=True)
    all_fragments = list(
        table_chunks(
            args.table2, args.sheet2, args.header_row2, FRAGMENT_REQUIRED, 10000
        )
    )
    if not all_fragments:
        raise ValueError("Table 2 has no data records.")
    f = fragment_table(pd.concat(all_fragments, ignore_index=True))
    if args.chem_features:
        f = add_chemistry(f, out)
    frag_lookup = f.set_index("fragment_id")
    f.to_csv(out / "fragments.csv", index=False)
    writers = []
    report = {
        "study_id": STUDY,
        "doi": DOI,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "arguments": vars(args),
        "warnings": [],
        "inputs": {},
        "assay": {
            "cell_line": "A375",
            "system": "lysate",
            "concentration_uM": 25,
            "compound_incubation_min": 60,
            "compound_temperature": "room_temperature",
            "probe": "DBIA",
            "probe_uM": 500,
            "probe_incubation_min": 60,
            "primary_screen_replicates": 1,
            "ratio_direction": "DMSO / compound",
            "reported_sites": 45056,
            "reported_compounds": 940,
        },
        "software": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    for name in ("openpyxl", "rdkit"):
        try:
            report["software"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    for role in ("table2", "table3"):
        p = Path(getattr(args, role))
        report["inputs"][role] = {"path": str(p.resolve()), "sha256": file_hash(p)}
    report["fragment_records"] = len(f)
    counter = Counter()
    ratio_audit = {}
    seen_sites = set()
    site_status = Counter()
    motif_status = Counter()
    site_writer = None
    interaction_cols = [
        "study_id",
        "source_record_number",
        "source_ratio_column",
        "site_id",
        "fragment_id",
        "competition_ratio",
        "concentration_uM",
        "incubation_min",
    ]
    iw = CSVWriter(out / "interactions.csv.gz", interaction_cols)
    writers.append(iw)
    bad = CSVWriter(
        out / "invalid_measurements.csv.gz",
        [
            "source_record_number",
            "site_id",
            "source_ratio_column",
            "raw_value",
            "reason",
        ],
    )
    writers.append(bad)
    try:
        for chunk in table_chunks(
            args.table3, args.sheet3, args.header_row3, SITE_REQUIRED, args.chunk_sites
        ):
            chunk = chunk.reset_index(drop=True)
            ratio_cols = [c for c in chunk if RATIO_RE.fullmatch(c)]
            unknown = [c for c in chunk if c.endswith("_ratio") and c not in ratio_cols]
            if unknown:
                raise ValueError(
                    f"Unrecognized ratio columns, refusing silent omission: {unknown[:10]}"
                )
            if not ratio_cols:
                raise ValueError(
                    "No P<plate>_<well>[_ent]_ratio columns found in Table 3."
                )
            if not ratio_audit:
                ratio_audit = {c: Counter() for c in ratio_cols}
                mapping = pd.DataFrame(
                    {
                        "source_ratio_column": ratio_cols,
                        "fragment_id": [c[:-6] for c in ratio_cols],
                    }
                )
                mapping["fragment_mapped"] = mapping.fragment_id.isin(frag_lookup.index)
                mapping.to_csv(out / "column_mapping_audit.csv", index=False)
                missing_ids = mapping.loc[
                    ~mapping.fragment_mapped, "fragment_id"
                ].tolist()
                report["ratio_columns"] = len(ratio_cols)
                report["unmapped_fragment_ids"] = missing_ids
                report["table2_fragments_without_ratio_column"] = sorted(
                    set(frag_lookup.index) - set(mapping.fragment_id)
                )
                if missing_ids and not args.allow_unmapped_fragments:
                    raise ValueError(
                        f"{len(missing_ids)} Table-3 fragments missing from Table 2; see column_mapping_audit.csv. "
                        "Supply full Table 2. --allow-unmapped-fragments is for an explicit partial-data audit."
                    )
                if missing_ids:
                    report["warnings"].append(
                        "Partial fragment mapping: unmapped interactions excluded from ML export."
                    )
            sites = site_table(chunk, counter["sites"] + 1, args.flank)
            # Exact source accession-position duplicate fails even across chunk boundaries.
            keys = list(zip(sites["accession"], sites["Cysteine"].map(text)))
            normalized = [
                sid if not pd.isna(sid) else str(key)
                for sid, key in zip(sites.site_id, keys)
            ]
            if len(set(normalized)) != len(normalized) or seen_sites.intersection(
                normalized
            ):
                raise ValueError(
                    "Duplicate accession-position records in Table 3. Resolve rather than silently average or duplicate."
                )
            seen_sites.update(normalized)
            site_status.update(sites.sequence_validation)
            motif_status.update(sites.motif_check)
            counts = {
                k: np.zeros(len(chunk), dtype=np.int32)
                for k in ("n_measured", "n_missing", "n_invalid")
            }
            for col in ratio_cols:
                fragment = col[:-6]
                values, status = parse_ratios(chunk[col])
                ratio_audit[col].update(status)
                counts["n_measured"] += status.eq("valid").to_numpy(dtype=np.int32)
                counts["n_missing"] += status.eq("missing").to_numpy(dtype=np.int32)
                counts["n_invalid"] += (~status.isin(["valid", "missing"])).to_numpy(
                    dtype=np.int32
                )
                invalid = ~status.isin(["valid", "missing"])
                if invalid.any():
                    b = sites.loc[invalid, ["source_record_number", "site_id"]].copy()
                    b["source_ratio_column"] = col
                    b["raw_value"] = chunk.loc[invalid, col].map(text)
                    b["reason"] = status[invalid]
                    bad.write(b)
                good = status.eq("valid")
                if not good.any():
                    continue
                measured = values[good]
                x = sites.loc[
                    good,
                    [
                        "source_record_number",
                        "site_id",
                        "ActiveSite",
                        "site_ml_eligible",
                    ],
                ].copy()
                x["study_id"] = STUDY
                x["source_ratio_column"] = col
                x["fragment_id"] = fragment
                x["competition_ratio"] = measured
                x["concentration_uM"] = 25
                x["incubation_min"] = 60
                x["assay_context"] = "A375_lysate"
                iw.write(x)
            for col, arr in counts.items():
                sites[col] = arr
            if site_writer is None:
                site_writer = CSVWriter(out / "sites.csv.gz", sites.columns)
                writers.append(site_writer)
            site_writer.write(sites)
            counter["sites"] += len(chunk)
            print(
                f"Processed {counter['sites']:,} sites; {iw.count:,} measured pairs.",
                flush=True,
            )
        if counter["sites"] == 0:
            raise ValueError("Table 3 has no data records.")
        if counter["sites"] != 45056 or report["ratio_columns"] != 940 or len(f) != 940:
            report["warnings"].append(
                "Input dimensions differ from paper (45,056 sites; 940 compounds). This may be a subset or header-preview file."
            )
        if not args.chem_features:
            report["warnings"].append(
                "SMILES retained exactly but not chemically validated; rerun with --chem-features before molecular modeling."
            )
        report["warnings"].append(
            "Primary screen is single-replicate lysate engagement; labels do not establish direct binding or cellular activity."
        )
        report["status"] = "completed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        raise
    finally:
        for writer in writers:
            writer.close()
        report.update(
            site_records=counter["sites"],
            measured_interactions=iw.count,
            invalid_measurements=bad.count,
            sequence_validation=dict(site_status),
            motif_checks=dict(motif_status),
        )
        if ratio_audit:
            audit = pd.DataFrame(
                [
                    {
                        "source_ratio_column": c,
                        **{
                            k: v.get(k, 0)
                            for k in [
                                "valid",
                                "missing",
                                "not_numeric",
                                "nonfinite",
                                "nonpositive",
                            ]
                        },
                    }
                    for c, v in ratio_audit.items()
                ]
            )
            audit.to_csv(out / "measurement_audit.csv", index=False)
            report["measurement_status_totals"] = {
                k: int(audit[k].sum()) for k in audit if k != "source_ratio_column"
            }
        (out / "run_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return report


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--table2", required=True, help="Full fragment library file (Table 2)."
    )
    p.add_argument(
        "--table3", required=True, help="Full processed engagement matrix (Table 3)."
    )
    p.add_argument(
        "--sheet2",
        default="table2",
        help="Worksheet if Table 2 is in a multi-sheet XLSX.",
    )
    p.add_argument(
        "--sheet3",
        default="table3",
        help="Worksheet if Table 3 is in a multi-sheet XLSX.",
    )
    p.add_argument(
        "--header-row2",
        type=int,
        default=0,
        help="1-based header row; 0 auto-detects in first 50 rows.",
    )
    p.add_argument("--header-row3", type=int, default=0)
    p.add_argument("--out", required=True, help="New or empty output directory.")
    p.add_argument(
        "--chunk-sites",
        type=int,
        default=250,
        help="Streaming chunk size; lower to reduce RAM use.",
    )
    p.add_argument(
        "--flank",
        type=int,
        default=15,
        help="Residues on each side of cysteine; terminal padding X.",
    )
    p.add_argument(
        "--allow-unmapped-fragments",
        action="store_true",
        help="Keep unmapped observations for audit, omit from ML export.",
    )
    p.add_argument(
        "--chem-features",
        action="store_true",
        help="RDKit chemical validation, InChIKeys and chiral fingerprints.",
    )
    return p


if __name__ == "__main__":
    try:
        report = run(parser().parse_args())
        print(
            f"Done: {report['measured_interactions']:,} measured pairs. Read run_report.json before training."
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

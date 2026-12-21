"""Extract cysteine-centered features from a local AlphaFold DB monomer PDB release."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from cys_core import digest, fasta
from scipy.spatial import cKDTree

AA = "ACDEFGHIKLMNPQRSTVWY"
COLUMNS = [
    "mapped",
    "residue_rsa",
    "sidechain_sasa_A2",
    "sg_sasa_A2",
    "helix",
    "strand",
    "coil",
    "heavy_atoms_6A",
    "residues_7p5A",
    "nonlocal_residues_7p5A",
] + [f"fraction_{aa}_7p5A" for aa in AA]
SCHEMA = "af_cys_v1"
AF_FILE = re.compile(r"AF-(.+)-F(\d+)-model_v(\d+)\.pdb(?:\.gz)?$")


def index_files(root, release):
    models = defaultdict(dict)
    for path in sorted(Path(root).rglob("AF-*.pdb*")):
        hit = AF_FILE.fullmatch(path.name)
        if hit and int(hit[3]) == release:
            fragments = models[hit[1]]
            if int(hit[2]) in fragments:
                raise ValueError(
                    f"Duplicate fragment for {hit[1]} in release {release}: {path}"
                )
            fragments[int(hit[2])] = path
    if not models:
        raise ValueError(
            f"No AF-<accession>-F<n>-model_v{release}.pdb or .pdb.gz under {root}"
        )
    return models


def site_rows(table):
    src = Path(table)
    source = src / "sites.csv.gz" if src.is_dir() else src
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    required = {"accession", "position_1based"}
    if not required.issubset(frame):
        raise ValueError(
            f"{source} is missing columns: {sorted(required - set(frame))}"
        )
    frame = frame[
        [c for c in ("site_id", "accession", "position_1based") if c in frame]
    ].copy()
    frame.insert(0, "input_row", np.arange(1, len(frame) + 1))
    pos = pd.to_numeric(frame.position_1based, errors="coerce")
    valid_pos = pos.ge(1) & pos.lt(2**63) & pos.mod(1).eq(0)
    valid = frame.loc[valid_pos & frame.accession.str.strip().ne("")].copy()
    valid["pos"] = pos.loc[valid.index].astype("int64")
    key = valid.accession + ":" + valid.pos.astype(str)
    rejected = frame.loc[~frame.index.isin(valid.index)].copy()
    rejected["reason"] = np.where(
        ~valid_pos.loc[rejected.index], "invalid_position", "missing_accession"
    )
    if "site_id" in frame:
        matching = valid.site_id.eq(key)
        mismatches = valid.loc[~matching, frame.columns].assign(
            reason="site_key_mismatch"
        )
        rejected = pd.concat([rejected, mismatches]).sort_index()
        valid = valid.loc[matching].copy()
    valid["site_id"] = key.loc[valid.index]
    sites = (
        valid[["site_id", "accession", "pos"]].drop_duplicates().reset_index(drop=True)
    )
    return sites, rejected


def describe_file(path, reference, positions):
    import mdtraj as md

    # AlphaFold DB PDBs use the CA B-factor for residue pLDDT. Keep residue
    # identifiers for this join; DSSP/SASA use the same parsed topology below.
    opener = gzip.open if path.suffix == ".gz" else open
    confidence = {}
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                number = int(line[22:26])
                if number in confidence or line[26].strip():
                    raise ValueError("Ambiguous PDB residue identifier")
                confidence[number] = float(line[60:66])
    traj = md.load_pdb(str(path), standard_names=False)
    top = traj.topology
    if traj.n_frames != 1 or top.n_chains != 1:
        raise ValueError("Expected one monomer chain and one frame")
    residues = list(top.residues)
    sequence = "".join(r.code or "X" for r in residues)
    start = reference.find(sequence)
    if start < 0 or reference.find(sequence, start + 1) >= 0:
        return {}, "structure_sequence_mismatch_or_ambiguous"
    numbers = [r.resSeq for r in residues]
    if any(b != a + 1 for a, b in zip(numbers, numbers[1:])):
        raise ValueError("Non-contiguous coordinates")
    sites = [
        (pos, pos - 1 - start)
        for pos in positions
        if start < pos <= start + len(sequence)
    ]
    if not sites:
        return {}, "outside_model"
    xyz = traj.xyz[0] * 10.0  # MDTraj nm to angstrom
    atoms = list(top.atoms)
    owner = np.array([a.residue.index for a in atoms])
    if any(a.element is None or a.element.symbol == "H" for a in atoms):
        raise ValueError("Expected a standard heavy-atom AlphaFold DB model")
    tree = cKDTree(xyz)
    ss = md.compute_dssp(traj, simplified=True)[0]
    targets = [a.index for _, idx in sites for a in residues[idx].atoms]
    area = (
        md.shrake_rupley(
            traj,
            mode="atom",
            probe_radius=0.14,
            n_sphere_points=960,
            atom_indices=targets,
        )[0]
        * 100.0
    )
    found = {}
    for pos, idx in sites:
        r = residues[idx]
        names = {a.name: a.index for a in r.atoms}
        required = {"N", "CA", "C", "O", "CB", "SG"}
        if (
            r.name != "CYS"
            or not required.issubset(names)
            or ss[idx] not in ("H", "E", "C")
        ):
            continue
        plddt = confidence[r.resSeq]
        if not 0 <= plddt <= 100:
            raise ValueError("Invalid pLDDT")
        sg = xyz[names["SG"]]
        close = tree.query_ball_point(sg, 6)
        outer = tree.query_ball_point(sg, 7.5)
        others = np.unique(owner[outer])
        others = others[others != idx]
        composition = [sequence[j] for j in others]
        fractions = [composition.count(aa) / max(len(others), 1) for aa in AA]
        vector = [
            1,
            area[list(names.values())].sum() / 167.0,
            area[names["CB"]] + area[names["SG"]],
            area[names["SG"]],
            ss[idx] == "H",
            ss[idx] == "E",
            ss[idx] == "C",
            np.count_nonzero(owner[close] != idx),
            len(others),
            np.count_nonzero(abs(others - idx) > 10),
            *fractions,
        ]
        # Prefer the fragment in which this residue is farthest from an edge.
        found[pos] = (min(idx, len(sequence) - 1 - idx), plddt, vector, r.resSeq)
    return found, "outside_model_or_incomplete_site"


def extract(table, fasta_path, structures, release, out, allow_all_unmapped=False):
    import mdtraj

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use a fresh extraction directory")
    sites, rejected = site_rows(table)
    rejected.to_csv(out / "rejected_site_rows.csv.gz", index=False)
    print(
        f"Rejected {len(rejected):,} input rows. See rejected_site_rows.csv.gz.",
        flush=True,
    )
    if sites.empty:
        raise ValueError("No rows with a usable accession and site coordinate.")
    ref = fasta(fasta_path)
    models = index_files(structures, release)
    matrix = np.zeros((len(sites), len(COLUMNS)), dtype=np.float32)
    sites["status"] = "missing_model"
    sites["model_file"] = ""
    sites["pdb_resseq"] = np.nan
    sites["plddt"] = np.nan
    sources = []
    groups = sites.groupby("accession", sort=False)
    for n, (acc, rows) in enumerate(groups, 1):
        seq = ref.get(acc, "")
        valid = {
            r.pos: r.Index
            for r in rows.itertuples()
            if r.pos <= len(seq) and seq[r.pos - 1] == "C"
        }
        sites.loc[rows.index.difference(list(valid.values())), "status"] = (
            "reference_mismatch"
        )
        best = {}
        for fragment, path in sorted(models.get(acc, {}).items()):
            if not valid:
                continue
            try:
                found, reason = describe_file(path, seq, valid)
            except Exception as exc:
                raise RuntimeError(f"Could not process {path}: {exc}") from exc
            sources.append((acc, fragment, path.name, digest(path)))
            sites.loc[list(valid.values()), "status"] = reason
            for pos, (margin, conf, values, resseq) in found.items():
                if pos not in best or (margin, conf) > best[pos][:2]:
                    best[pos] = (margin, conf, values, resseq, path.name)
        for pos, (_, conf, vector, resseq, name) in best.items():
            i = valid[pos]
            matrix[i] = vector
            sites.loc[i, ["status", "plddt", "pdb_resseq", "model_file"]] = [
                "mapped",
                conf,
                resseq,
                name,
            ]
        if n == 1 or n % 50 == 0 or n == len(groups):
            print(
                f"Processed {n}/{len(groups)} accessions; {int(matrix[:, 0].sum())} mapped sites",
                flush=True,
            )
    pd.concat([sites, pd.DataFrame(matrix, columns=COLUMNS)], axis=1).to_csv(
        out / "site_features.csv.gz", index=False
    )
    pd.DataFrame(
        sources, columns=["accession", "fragment", "filename", "sha256"]
    ).to_csv(out / "models.csv.gz", index=False)
    if not matrix[:, 0].any() and not allow_all_unmapped:
        raise ValueError(
            "Zero sites mapped. Inspect site_features.csv.gz and the selected release."
        )
    spec = json.dumps(
        dict(schema=SCHEMA, release=int(release), mdtraj=mdtraj.__version__),
        sort_keys=True,
    )
    dest = out / "site_af.npz"
    with NamedTemporaryFile(dir=out, suffix=".npz", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        np.savez_compressed(
            temp,
            site_ids=sites.site_id.to_numpy(dtype=str),
            vectors=matrix,
            plddt=sites.plddt.to_numpy(float),
            columns=COLUMNS,
            spec=spec,
            fasta_sha256=digest(fasta_path),
        )
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    print(sites.status.value_counts().to_string(), flush=True)
    print(dest.resolve())


def load_block(path, ids, fasta_path):
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["fasta_sha256"]) != digest(fasta_path)
            or z["columns"].tolist() != COLUMNS
        ):
            raise ValueError("AlphaFold cache FASTA or feature-column mismatch")
        spec = str(z["spec"])
        if json.loads(spec)["schema"] != SCHEMA:
            raise ValueError("Unsupported AlphaFold cache schema")
        idx = pd.Index(z["site_ids"]).get_indexer(ids)
        if (idx < 0).any():
            raise ValueError(
                "Cache missing requested site rows. Extract features for these sites first."
            )
        values = z["vectors"][idx]
        if values.shape != (len(ids), len(COLUMNS)) or not np.isfinite(values).all():
            raise ValueError("Invalid structure features")
        return values, z["plddt"][idx], spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merged", required=True, help="Merged directory or site/query CSV")
    p.add_argument("--fasta", required=True)
    p.add_argument("--structures", required=True)
    p.add_argument(
        "--release", required=True, type=int, help="Version suffix on AFDB filenames"
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--allow-all-unmapped",
        action="store_true",
        help="Allow an all-missing cache for new query sites after reviewing coverage",
    )
    a = p.parse_args()
    extract(a.merged, a.fasta, a.structures, a.release, a.out, a.allow_all_unmapped)

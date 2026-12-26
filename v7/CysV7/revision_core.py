"""Feature definitions and LightGBM settings adapted from CysFragBench v1.0.0."""

import gc
import gzip
import hashlib
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder

KEY = ["study_id", "condition_id", "site_id"]
DESCRIPTORS = [
    "MolWt",
    "MolLogP",
    "MolMR",
    "TPSA",
    "LabuteASA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "HeavyAtomCount",
    "NumHeteroatoms",
    "FractionCSP3",
    "RingCount",
    "NumAromaticRings",
    "NumAliphaticRings",
    "NumSaturatedRings",
    "NHOHCount",
]
AA = "ACDEFGHIKLMNPQRSTVWYX-"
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
PATTERNS = [Chem.MolFromSmarts(s) for s in WARHEADS.values()]
assert all(PATTERNS)


def chemistry(compounds):
    reports = []
    for row in compounds.itertuples(index=False):
        mol = Chem.MolFromSmiles(row.canonical_isomeric_smiles)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid input molecule {row.compound_id}")
        flags = {k: int(mol.HasSubstructMatch(p)) for k, p in zip(WARHEADS, PATTERNS)}
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        reports.append(
            dict(
                compound_id=row.compound_id,
                scaffold=scaffold or "__acyclic__",
                unassigned=int(not any(flags.values())),
                **flags,
            )
        )
    audit = pd.DataFrame(reports).set_index("compound_id")
    matrices = {}
    matrices["warhead"] = sparse.csr_matrix(
        audit.drop(columns="scaffold").values, dtype=np.float32
    )
    return audit, matrices


def fasta(path):
    """Accept plain accession IDs or sp|accession|entry, preserving isoform suffix."""
    opener = gzip.open if str(path).endswith(".gz") else open
    result, name, chunks = {}, None, []

    def flush():
        if name is not None:
            seq = "".join(chunks).upper().rstrip("*")
            if not seq or not re.fullmatch("[A-Z]+", seq):
                raise ValueError(f"Invalid sequence for {name}")
            if name in result and seq != result[name]:
                raise ValueError(f"Conflicting FASTA sequences for {name}")
            result[name] = seq

    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                flush()
                key = line[1:].split()[0]
                name = key.split("|")[1] if key.startswith(("sp|", "tr|")) else key
                chunks = []
            elif line.strip():
                if name is None:
                    raise ValueError("Missing FASTA header")
                chunks.append(line.strip())
    flush()
    return result


def validate(row, seq, radius):
    try:
        pos = int(row.position_1based)
    except (TypeError, ValueError):
        return "invalid_position", ""
    if row.site_id != f"{row.accession}:{pos}":
        return "site_key_mismatch", ""
    if not seq:
        return "missing_accession", ""
    i = pos - 1
    if i < 0 or i >= len(seq) or seq[i] != "C":
        return "residue_mismatch", ""
    if row.protein_sequence and row.protein_sequence.upper() != seq:
        return "sequence_conflict", ""
    motif = row.motif.upper().strip()
    if motif:
        h = len(motif) // 2
        observed = ("-" * h + seq + "-" * h)[i : i + 2 * h + 1]
        if motif.replace("_", "-") != observed:
            return "motif_mismatch", ""
    if row.peptide:
        parts = row.peptide.upper().split(".")
        marked = parts[1] if len(parts) == 3 else row.peptide.upper()
        marked = marked.replace("M*", "M")
        peptide = marked.replace("#", "")
        offsets = {
            len(marked[: m.start()].replace("#", "")) for m in re.finditer("C#", marked)
        }
        if not re.fullmatch("[A-Z]+", peptide):
            return "unsupported_peptide_format", ""
        if not any(
            seq.startswith(peptide, i - j)
            for j, res in enumerate(peptide)
            if res == "C" and i >= j and (not offsets or j in offsets)
        ):
            return "peptide_mismatch", ""
    return "valid", ("-" * radius + seq + "-" * radius)[i : i + 2 * radius + 1]


def windows_matrix(windows):
    columns = [
        [j * len(AA) + AA.index(c if c in AA else "X") for j, c in enumerate(window)]
        for window in windows
    ]
    cols = np.asarray(columns).ravel()
    width = len(windows[0])
    rows = np.repeat(np.arange(len(windows)), width)
    return sparse.csr_matrix(
        (np.ones(len(cols), np.float32), (rows, cols)),
        shape=(len(windows), len(AA) * width),
    )


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_annotations(merged, reference, radius):
    ann = pd.read_csv(
        Path(merged) / "site_annotations.csv.gz",
        keep_default_na=False,
        low_memory=False,
    )
    result = [
        validate(r, reference.get(r.accession, ""), radius) for r in ann.itertuples()
    ]
    ann[["validation", "window"]] = pd.DataFrame(result, index=ann.index)
    return ann


def log(*message):
    print(datetime.now().strftime("%H:%M:%S"), *message, flush=True)


def check(ok, message):
    if not ok:
        raise ValueError(message)


CATS = ["cell_line", "assay_system"]
NUM = ["concentration_uM", "incubation_min"]
KEYS = (
    ["observation_id", "study_id", "condition_id", "compound_id", "site_id"]
    + CATS
    + NUM
)


def fit_context(d):
    return OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(d[CATS])


def context_matrix(enc, d):
    numeric = d[NUM].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError("Invalid dose/time")
    return sparse.hstack([enc.transform(d[CATS]), np.log1p(numeric)], format="csr")


class FeatureStore:
    def __init__(self, a, audit_dir):
        merged = Path(a.merged)
        reference = fasta(a.fasta)
        annotations = read_annotations(merged, reference, a.radius)
        annotations.drop(columns="protein_sequence").to_csv(
            audit_dir / "sequence_audit.csv.gz", index=False
        )
        self.good = annotations.loc[
            annotations.validation.eq("valid"), ["condition_id", "site_id"]
        ].drop_duplicates()
        sites = (
            annotations.loc[annotations.validation.eq("valid")]
            .drop_duplicates("site_id")
            .set_index("site_id")
        )
        if sites.empty:
            raise ValueError(
                "No sequence-validated sites. Inspect sequence_audit.csv.gz"
            )
        self.sites = sites
        compounds = pd.read_csv(merged / "compounds.csv", keep_default_na=False)
        compounds = compounds[
            compounds.structure_valid.astype(str).str.lower().eq("true")
        ]
        if compounds.compound_id.duplicated().any():
            raise ValueError("Duplicate compounds")
        self.chem, self.blocks = chemistry(compounds)
        self.chem["connectivity"] = compounds.set_index("compound_id").connectivity_id
        self.chem.to_csv(audit_dir / "chemical_audit.csv")
        self.blocks["window"] = windows_matrix(sites.window.tolist())


def site_blocks(mode):
    if isinstance(mode, tuple):
        return mode
    return {
        "fragment": ("context",),
        "window": ("window", "context"),
        "window_esm": ("window", "context", "esm"),
    }[mode]


def batch_matrix(store, frag, d, enc):
    ci = d.chem_row.to_numpy()
    blocks = [frag[ci], store.blocks["warhead"][ci]]
    si = d.site_row.to_numpy()
    for key in site_blocks(store.mode):
        blocks.append(
            context_matrix(enc, d) if key == "context" else store.blocks[key][si]
        )
    return sparse.hstack(blocks, format="csr", dtype=np.float32)


def train_matrix(store, frag, tr, enc):
    # Assemble CSR in bounded chunks. Avoid a second full training matrix.
    sizes = np.diff(frag.indptr) + np.diff(store.blocks["warhead"].indptr)
    nnz = int(
        np.bincount(tr.chem_row.to_numpy(), minlength=len(sizes))
        @ sizes.astype(np.int64)
    )
    nnz += len(tr) * (len(CATS) + len(NUM))
    site_counts = np.bincount(
        tr.site_row.to_numpy(), minlength=len(store.sites)
    ).astype(np.int64)
    for key in site_blocks(store.mode):
        if key != "context":
            nnz += int(site_counts @ np.diff(store.blocks[key].indptr).astype(np.int64))
    log(
        f"Training entries up to {nnz:,}. CSR estimate {nnz * (12 if nnz >= 2**31 - 1 else 8) / 2**30:.1f} GiB plus temporary arrays and LightGBM"
    )
    vals = np.empty(nnz, np.float32)
    cols = np.empty(nnz, np.int32)
    ptr = np.empty(len(tr) + 1, np.int64 if nnz >= 2**31 - 1 else np.int32)
    ptr[0] = 0
    step = 100000
    for i in range(0, len(tr), step):
        x = batch_matrix(store, frag, tr.iloc[i : i + step], enc)
        j = int(ptr[i])
        vals[j : j + x.nnz] = x.data
        cols[j : j + x.nnz] = x.indices
        ptr[i + 1 : i + 1 + x.shape[0]] = x.indptr[1:].astype(ptr.dtype) + j
        if i % 2000000 == 0:
            log("Built", i + x.shape[0], "of", len(tr), "rows")
    return sparse.csr_matrix(
        (vals[: ptr[-1]], cols[: ptr[-1]], ptr), shape=(len(tr), x.shape[1])
    )


def load_sites(store, args):
    wanted = store.sites.index
    ref = digest(args.fasta)
    result = {}
    for key, file in [("esm", args.esm)]:
        with np.load(file, allow_pickle=False) as z:
            check(str(z["fasta_sha256"]) == ref, f"{key} FASTA mismatch")
            idx = pd.Index(z["site_ids"])
            check(idx.is_unique, f"Duplicate {key} IDs")
            ix = idx.get_indexer(wanted)
            check(
                (ix >= 0).all(),
                f"Missing {key} rows for {(ix < 0).sum()} validated sites",
            )
            raw = z["vectors"]
            check(raw.ndim == 2 and len(raw) == len(idx), f"Invalid {key} shape")
            v = raw[ix].astype(np.float32)
            if key == "esm":
                result.update(
                    checkpoint=str(z["checkpoint"]),
                    layer=int(z["layer"]),
                    esm_width=v.shape[1],
                )
                check(v.shape[1] >= 64, "ESM vector width below 64")
                # Same fixed Gaussian projection as benchmark.py, never fitted on labels.
                if v.shape[1] > 64:
                    rng = np.random.default_rng(314)
                    projection = rng.standard_normal(
                        (v.shape[1], 64), dtype=np.float32
                    ) / np.sqrt(np.float32(64))
                    v = v @ projection

            check(np.isfinite(v).all(), "Nonfinite ESM")
            store.blocks[key] = sparse.csr_matrix(v)
    log("ESM", result)
    return result


def physchem(store, directory):
    x = pd.read_csv(directory / "compounds.csv", keep_default_na=False)
    x = x[x.structure_valid.astype(str).str.lower() == "true"].set_index("compound_id")
    # Same named RDKit functions as Molfeat 1.0.0 without augmentation or standardization.
    funcs = [getattr(Descriptors, k) for k in DESCRIPTORS]
    a = []
    for smi in x.loc[store.chem.index, "canonical_isomeric_smiles"]:
        m = Chem.MolFromSmiles(smi)
        a.append([fn(m) for fn in funcs])
    v = np.array(a, np.float32)
    check(np.isfinite(v).all(), "Invalid descriptor")
    return sparse.csr_matrix(v)


def fit(store, frag, tr, te, arm, jobs):
    seed, trees = 314, store.trees
    modes = {
        "D": ("context",),
        "DE": ("context", "esm"),
        "DW": ("window", "context"),
        "DWE": ("window", "context", "esm"),
        "CAT": ("context",),
        "SHUFFLE": ("sw", "context", "se"),
    }
    store.mode = modes[arm]
    enc = fit_context(tr)
    kwargs = {}
    x = train_matrix(store, frag, tr, enc)
    if arm == "CAT":

        def append_id(x0, b):
            return sparse.hstack(
                [x0, sparse.csr_matrix((b.site_row.to_numpy(np.float32) + 1)[:, None])],
                format="csr",
            )

        x = append_id(x, tr)
        kwargs["categorical_feature"] = [x.shape[1] - 1]
    leaves, minimum, l2 = 31, 30, 1.0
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
    model = LGBMClassifier(**kw)

    def progress(env):
        if (env.iteration + 1) % 25 == 0:
            log("Tree", env.iteration + 1, "of", trees)

    log("Fitting", arm, x.shape, x.nnz)
    model.fit(x, tr.y, callbacks=[progress], **kwargs)
    del x
    gc.collect()
    pred = []
    for i in range(0, len(te), 20000):
        z = te.iloc[i : i + 20000]
        m = batch_matrix(store, frag, z, enc)
        pred.append(
            model.booster_.predict(
                append_id(m, z) if arm == "CAT" else m, num_threads=jobs
            )
        )
    return np.concatenate(pred)

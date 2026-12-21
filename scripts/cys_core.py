"""Frozen feature construction and input checks from site_specificity.py."""

from pathlib import Path

ROOT = Path("work")
TASK = "check"
JOBS = 8
MERGED = ROOT / "prepare/03_merged"
FASTA = Path("inputs/human.fasta")
BASE = ROOT / "reference"
PROJECT = ROOT
PREVIOUS = PROJECT / "molfeat_window_v1"
ESM = PROJECT / "sites_esm650.npz"
AF = PROJECT / "af_cache_v2/site_af.npz"
OUT = PROJECT / "site_specificity_v1"
REPS = 1000
SEED = 314
BUDGETS = (5, 10, 25, 50, 100)

import argparse
import gc
import importlib.metadata as metadata
import json
import zipfile
from datetime import datetime

from lightgbm import LGBMClassifier
from molfeat.calc.descriptors import RDKitDescriptors2D
from molfeat.calc.fingerprints import FPCalculator
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

# All except MACCS and the physicochemical panel have 2048 hashed columns.
# Bound path and atom-pair density for the 23-million-row training splits.
SPECS = {
    "ecfp4": dict(method="ecfp", length=2048, radius=2, includeChirality=True),
    "ecfp4_count": dict(
        method="ecfp-count", length=2048, radius=2, includeChirality=True
    ),
    "ecfp6": dict(method="ecfp", length=2048, radius=3, includeChirality=True),
    "fcfp4": dict(method="fcfp", length=2048, radius=2, includeChirality=True),
    "ecfp4_achiral": dict(method="ecfp", length=2048, radius=2, includeChirality=False),
    "rdkit_path4": dict(method="rdkit", length=2048, maxPath=4, numBitsPerFeature=1),
    "atom_pair5": dict(
        method="atompair",
        length=2048,
        maxDistance=5,
        includeChirality=True,
        countSimulation=False,
    ),
    "maccs": dict(method="maccs"),
}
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
ARCHIVE_ARMS = list(SPECS) + ["physchem16", "ecfp4_physchem16"]
CHEM = ["physchem16", "ecfp4_physchem16"]
SITE = ["fragment", "window", "window_esm", "window_esm_af"]
ARMS = [chem + "__" + site for chem in CHEM for site in SITE]
MODELS = ARMS + ["random"]
# Matched controls, incremental ESM/AF contrasts, and comparisons across chemistries.
PAIRS = [
    (k + i, k + j)
    for k in (0, 4)
    for i, j in [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (1, 3)]
]
PAIRS += [(i, i + 4) for i in range(4)]
LABELS = {
    "ALL": "Combined",
    "Gygi2021": "Kuljanin 2021",
    "Gygi2024": "Yang 2024",
    "CysLENS_2026": "Singh 2026",
}
KEY = ["study_id", "condition_id", "site_id"]
META = KEY + ["compound_id", "protein", "scaffold", "connectivity"]
ID = "observation_id"


"""Outcome-independent reagent and residue features. IDs are exact and one-based."""
import gzip
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse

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
    gens = [
        rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048, includeChirality=chiral
        )
        for chiral in (True, False)
    ]
    fingers = [[], []]
    reports = []
    for row in compounds.itertuples(index=False):
        mol = Chem.MolFromSmiles(row.canonical_isomeric_smiles)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid input molecule {row.compound_id}")
        for out, gen in zip(fingers, gens):
            out.append(gen.GetFingerprintAsNumPy(mol))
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
    matrices = {
        k: sparse.csr_matrix(np.asarray(v), dtype=np.float32)
        for k, v in zip(("chiral", "achiral"), fingers)
    }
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


def audit(run):
    check((run / "COMPLETE").is_file(), f"Missing COMPLETE in {run}")
    args = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["args"]
    a = pd.read_csv(run / "split_audit.csv", dtype={"fold": str})
    a = a.loc[a.split.eq("scaffold")].set_index("fold").sort_index()
    check(
        a.index.is_unique
        and len(a) >= 2
        and set(a.index) == set(map(str, range(int(args["folds"])))),
        f"Missing or repeated scaffold folds in {run}",
    )
    check(
        a.status.eq("scored").all()
        and a.shared_scaffold.eq(0).all()
        and a.train.eq(a.fitted_train_rows).all()
        and (a.train + a.test).eq(a.test.sum()).all()
        and (a.train_hits + a.test_hits).eq(a.test_hits.sum()).all(),
        f"Need complementary, fully fitted, scaffold-isolated folds in {run}",
    )
    return a[["train", "train_hits", "test", "test_hits"]], args


def path(run, f):
    return run / f"pred_scaffold_{f}.csv.gz"


def read(run, f, arms):
    cols = [s + "__lightgbm" for s in arms]
    d = pd.read_csv(
        path(run, f),
        usecols=[ID, *META, "y", *cols],
        dtype={k: "category" for k in META},
        keep_default_na=False,
        **(
            {"float_precision": "round_trip"}
            if int(pd.__version__.split(".")[0]) < 3
            else {}
        ),
    )
    check(
        d[ID].is_unique and not d[ID].eq("").any(),
        f"Invalid or duplicate IDs in {run}, fold {f}",
    )
    for k in META:
        check(not d[k].eq("").any() and not d[k].isna().any(), f"Empty {k} in fold {f}")
    for k in cols:
        check(np.isfinite(d[k]).all(), f"Invalid {k} in fold {f}")
    return d.rename(columns=dict(zip(cols, arms))).set_index(ID)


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

    def index(self, d):
        d = d.copy()
        d["site_row"] = self.sites.index.get_indexer(d.site_id)
        d["chem_row"] = self.chem.index.get_indexer(d.compound_id)
        if (d[["chem_row", "site_row"]] < 0).any().any():
            raise ValueError("Unmapped compound/site")
        return d


def observations(a, store, out):
    cols = KEYS + ["competition_ratio"]
    chunks = []
    audits = []
    for d in pd.read_csv(
        Path(a.merged) / "ml_condition_training.csv.gz", usecols=cols, chunksize=200000
    ):
        if len(chunks) % 10 == 0:
            log("Input rows processed", len(chunks) * 200000)
        if getattr(a, "assay_system", None):
            d = d[d.assay_system.eq(a.assay_system)].copy()
        cr = d.pop("competition_ratio")
        if not (np.isfinite(cr) & cr.gt(0)).all():
            raise ValueError("Bad competition ratio in training export")
        d["y"] = (cr >= a.high).astype(np.uint8)
        keep = (cr <= a.low) | (cr >= a.high)
        d["eligible_label"] = keep
        d = d.merge(
            store.good.assign(valid=True),
            on=["site_id", "condition_id"],
            how="left",
            validate="many_to_one",
        )
        d["retained"] = d.valid.eq(True) & d.eligible_label
        audits.append(
            d.groupby("study_id").agg(
                input_rows=("y", "size"),
                strict=("eligible_label", "sum"),
                retained=("retained", "sum"),
            )
        )
        chunks.append(d.loc[d.retained, KEYS + ["y"]])
    pd.concat(audits).groupby(level=0).sum().to_csv(out / "cohort_counts.csv")
    d = pd.concat(chunks, ignore_index=True)
    if d.empty or d.observation_id.duplicated().any():
        raise ValueError("Empty cohort or duplicated observation_id")
    d = store.index(d)

    d["protein"] = d.site_id.map(store.sites.accession).str.replace(
        r"-\d+$", "", regex=True
    )
    for col in ["scaffold", "connectivity"]:
        d[col] = d.compound_id.map(store.chem[col])
    for key in [
        "study_id",
        "condition_id",
        "site_id",
        "compound_id",
        "protein",
        "connectivity",
        "scaffold",
        *CATS,
    ]:
        d[key] = d[key].astype("category")
    return d


def metrics(y, p):
    y = np.asarray(y)
    n = len(y)
    both = len(np.unique(y)) == 2
    top = max(1, int(np.ceil(0.01 * n)))
    cut = np.partition(p, n - top)[n - top]
    above = p > cut
    tied = p == cut
    precision = (y[above].sum() + (top - above.sum()) * y[tied].mean()) / top
    return dict(
        n=n,
        hits=int(y.sum()),
        prevalence=y.mean(),
        AP=average_precision_score(y, p) if both else np.nan,
        AUROC=roc_auc_score(y, p) if both else np.nan,
        Brier=brier_score_loss(y, p),
        precision_top_1pct=precision,
    )


def rank(y, s):
    # Non-interpolated average precision at distinct score thresholds.
    idx = np.argsort(-s, kind="stable")
    scores = s[idx]
    cum = np.cumsum(y[idx])
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]) + 1, len(y)]
    h = cum[ends - 1]
    ap = (
        np.dot(np.diff(np.r_[0, h]), h / ends) / cum[-1] if cum[-1] < len(y) else np.nan
    )
    return ap, ends, h


def top(ends, h, k):
    # Exact expectation under uniformly random ordering within a score tie.
    j = np.searchsorted(ends, k)
    start, prev = (ends[j - 1], h[j - 1]) if j else (0, 0)
    size, pos, left = ends[j] - start, h[j] - prev, k - start
    hits = prev + left * pos / size
    if prev or left > size - pos:
        return hits, 1.0
    if pos == 0:
        return hits, 0.0
    t = np.arange(left)
    return hits, 1.0 - np.prod((size - pos - t) / (size - t))


def features(compounds, chem, original):
    ids = chem.index
    mols = [
        Chem.MolFromSmiles(x)
        for x in compounds.set_index("compound_id").loc[
            ids, "canonical_isomeric_smiles"
        ]
    ]
    calcs = {k: FPCalculator(**spec) for k, spec in SPECS.items()}
    calcs["physchem16"] = RDKitDescriptors2D(
        descrs=DESCRIPTORS, augment=False, do_not_standardize=True
    )
    check(
        list(calcs["physchem16"].columns) == DESCRIPTORS, "Descriptor column mismatch"
    )
    blocks = {}
    for name, calc in calcs.items():
        log("Computing", name, "for", len(ids), "compounds")
        rows = []
        for cid, mol in zip(ids, mols):
            try:
                x = np.asarray(calc(Chem.Mol(mol)), dtype=np.float32)
                check(
                    x.shape == (len(calc.columns),) and np.isfinite(x).all(),
                    "Bad vector",
                )
                rows.append(x)
            except Exception as exc:
                raise ValueError(f"{name} failed for {cid}. No rows dropped.") from exc
        blocks[name] = sparse.csr_matrix(np.stack(rows))
    for key, old in [("ecfp4", "chiral"), ("ecfp4_achiral", "achiral")]:
        check(
            (blocks[key] != original[old]).nnz == 0,
            f"{key} differs from original RDKit implementation",
        )
    count = blocks["ecfp4_count"]
    check(
        (count.sign() != blocks["ecfp4"]).nnz == 0 and (count.data > 1).any(),
        "Unexpected count fingerprint",
    )
    blocks["ecfp4_physchem16"] = sparse.hstack(
        [blocks["ecfp4"], blocks["physchem16"]], format="csr"
    )
    return blocks


def validate_reference(d, base, audit_table):
    # Derive fold membership from the archived test observations. Never rely on
    # pandas ordering of equal-size scaffolds across software versions.
    index = pd.Index(d[ID])
    check(index.is_unique, "Duplicate merged observations")
    folds = np.full(len(d), -1, np.int16)
    old = np.empty(len(d), float)
    for f, r in audit_table.iterrows():
        log("Matching archived predictions, fold", f)
        ref = read(base, f, ["full"])
        idx = index.get_indexer(ref.index)
        check(
            len(ref) == r.test
            and ref.y.sum() == r.test_hits
            and (idx >= 0).all()
            and (folds[idx] == -1).all(),
            f"Fold {f} has mismatched IDs/counts",
        )
        for k in META + ["y"]:
            check(
                np.array_equal(d[k].iloc[idx].to_numpy(), ref[k].to_numpy()),
                f"Fold {f} mismatch in {k}",
            )
        folds[idx] = int(f)
        old[idx] = ref.full.to_numpy()
        del ref, idx
    check((folds >= 0).all(), "Missing held-out records")
    for k in ("scaffold", "compound_id"):
        check(
            pd.Series(folds).groupby(d[k], observed=True).nunique().max() == 1,
            f"Leakage in {k}",
        )
    return folds, old


def site_blocks(mode):
    if isinstance(mode, tuple):
        return mode
    return {
        "fragment": ("context",),
        "window": ("window", "context"),
        "window_esm": ("window", "context", "esm"),
        "window_esm_af": ("window", "context", "esm", "af"),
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


def load_sites(store, args, esm_only=False):
    wanted = store.sites.index
    ref = digest(args.fasta)
    result = {}
    for key, file in [("esm", args.esm), ("af", args.af)]:
        if esm_only and key == "af":
            continue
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
            else:
                cols = [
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
                ]
                cols += [f"fraction_{aa}_7p5A" for aa in "ACDEFGHIKLMNPQRSTVWY"]
                spec = json.loads(str(z["spec"]))
                check(
                    spec.get("schema") == "af_cys_v1"
                    and z["columns"].tolist() == cols
                    and v.shape[1] == len(cols),
                    "Unsupported AF schema or columns",
                )
                check(
                    np.isin(v[:, 0], [0, 1]).all() and v[:, 0].sum() > 0,
                    "Check AF coverage",
                )
                result.update(
                    af_spec=spec, af_mapped=int(v[:, 0].sum()), validated_sites=len(v)
                )
            check(np.isfinite(v).all(), f"Nonfinite {key} features")
            store.blocks[key] = sparse.csr_matrix(v, dtype=np.float32)
            log(key, "aligned", v.shape)
    log("Site features", result)
    return result


def load_previous(folder, f, chem, n):
    p = folder / f"fold{f}_{chem}.npy"
    info = json.loads(p.with_suffix(".json").read_text())
    check(
        info["arm"] == chem and str(info["fold"]) == f and digest(p) == info["sha256"],
        f"Invalid saved window predictions {p}",
    )
    x = np.load(p, allow_pickle=False)
    check(
        x.shape == (n,) and np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all(),
        str(p),
    )
    return x, info["sha256"]


def alignment_state(d, folds, blocks, store):
    # Reconstruct the exact ordering and hash used to bind Molfeat prediction arrays.
    state = hashlib.sha256(folds.tobytes())
    for start in range(0, len(d), 300000):
        state.update(
            pd.util.hash_pandas_object(d.iloc[start : start + 300000], index=False)
            .to_numpy()
            .tobytes()
        )
    for name in ARCHIVE_ARMS + ["warhead", "window"]:
        mat = blocks[name] if name in blocks else store.blocks[name]
        for v in [mat.data, mat.indices, mat.indptr]:
            state.update(v.tobytes())
    return state


def verify_alignment(args, d, folds, blocks, store, fold_table):
    state = alignment_state(d, folds, blocks, store)
    check(
        (args.previous / "alignment.sha256").read_text().strip() == state.hexdigest(),
        "Previous feature or row hash mismatch. Use the original Molfeat inputs and environment.",
    )
    report = []
    for f, r in fold_table.iterrows():
        log("Checking saved arrays and IDs for fold", f)
        mask = folds == int(f)
        ids = pd.read_csv(
            args.previous / f"ids_{f}.csv.gz", dtype=str, keep_default_na=False
        )[ID]
        check(
            np.array_equal(ids.to_numpy(), d.loc[mask, ID].to_numpy()),
            f"Window ID order mismatch, fold {f}",
        )
        te = d.loc[mask, KEY + ["compound_id"]]
        check(
            not te.duplicated().any(),
            f"Duplicate fragment in a ranking group in fold {f}",
        )
        row = dict(
            fold=f,
            rows=int(mask.sum()),
            hits=int(d.loc[mask, "y"].sum()),
            matched_ids=True,
            shared_scaffolds=0,
        )
        for chem in CHEM:
            _, row[chem + "_sha256"] = load_previous(args.previous, f, chem, len(ids))
        report.append(row)
    return state.hexdigest(), report


def js(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def table(data, path):
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(data).to_csv(
        tmp, index=False, compression="gzip" if path.suffix == ".gz" else None
    )
    tmp.replace(path)


def finish(folder, name, files):
    tmp = folder / (name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for item in files:
            z.write(folder / item, item)
    tmp.replace(folder / (name + ".zip"))
    (folder / "COMPLETE").write_text("Complete\n")
    log("Complete.", folder / (name + ".zip"))


def parser():
    p = argparse.ArgumentParser()
    for k, v in dict(
        merged=MERGED,
        base=BASE,
        previous=PREVIOUS,
        step1=OUT,
        fasta=FASTA,
        esm=ESM,
        af=AF,
    ).items():
        p.add_argument("--" + k, type=Path, default=v)
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=314)
    return p


def receipt(a):
    for folder in (a.step1, a.previous, a.base):
        check((folder / "COMPLETE").is_file(), f"Missing COMPLETE in {folder}")
    b = js(a.step1 / "manifest.json")
    check(
        b["previous_sha256"] == digest(a.previous / "manifest.json"),
        "Wrong Molfeat archive",
    )
    check(
        b["alignment"] == (a.previous / "alignment.sha256").read_text().strip(),
        "Alignment changed",
    )
    check(
        b["split_audit_sha256"] == digest(a.base / "split_audit.csv"), "Wrong base run"
    )
    check(
        b["arms"] == ARMS and js(a.previous / "manifest.json")["arms"] == ARCHIVE_ARMS,
        "Unexpected model list",
    )
    check(
        b["physchem16"] == DESCRIPTORS and b["fingerprints"] == SPECS,
        "Fragment settings differ",
    )
    check(a.reps >= 2, "Need at least 2 bootstrap draws")
    return b


def rebuild(a, folder):
    b = receipt(a)
    for file in [a.fasta] + [
        a.merged / k
        for k in (
            "compounds.csv",
            "site_annotations.csv.gz",
            "ml_condition_training.csv.gz",
        )
    ]:
        check(digest(file) == b["input_sha256"][file.name], f"Changed input {file}")
    ft, cfg = audit(a.base)
    check(
        list(ft.index) == b["folds"] and cfg == b["reference_config"],
        "Base settings differ",
    )
    for pkg, v in b["versions"].items():
        if metadata.version(pkg) != v:
            log("Version differs:", pkg, metadata.version(pkg), "archived", v)
    a.radius, a.low, a.high = [cfg[k] for k in ("radius", "low", "high")]
    log("Reconstructing original cohort. No fitting in this step.")
    st = FeatureStore(a, folder)
    comp = pd.read_csv(a.merged / "compounds.csv", keep_default_na=False)
    comp = comp[comp.structure_valid.astype(str).str.lower().eq("true")].copy()
    blocks = features(comp, st.chem, st.blocks)
    d = observations(a, st, folder)
    folds, old = validate_reference(d, a.base, ft)
    del old
    alignment, report = verify_alignment(a, d, folds, blocks, st, ft)
    check(
        report == b["window_sources"] and alignment == b["alignment"],
        "Step 1 alignment mismatch",
    )
    return b, st, comp, blocks, d, folds


def predict(store, frag, tr, te, seed, jobs):
    enc = fit_context(tr)
    x = train_matrix(store, frag, tr, enc)
    clf = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=30,
        reg_lambda=1.0,
        n_jobs=jobs,
        verbosity=-1,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
    )

    def progress(env):
        if (env.iteration + 1) % 25 == 0:
            log("Tree", env.iteration + 1, "of", env.end_iteration)

    log("Fitting LightGBM", x.shape, "nonzero entries", x.nnz)
    clf.fit(x, tr.y, callbacks=[progress])
    del x
    gc.collect()
    scores = []
    for i in range(0, len(te), 20000):
        if i % 1000000 == 0:
            log("Scoring", i, "of", len(te))
        scores.append(
            clf.booster_.predict(
                batch_matrix(store, frag, te.iloc[i : i + 20000], enc), num_threads=jobs
            )
        )
    return np.concatenate(scores)

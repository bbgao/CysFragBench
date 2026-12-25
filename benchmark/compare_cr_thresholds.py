"""Compare the V4 controls and verified CR2 group summaries without fitting.

From the repository root
    python benchmark/compare_cr_thresholds.py
Optional overrides
    --cr4 PATH --cr2 PATH --out DIRECTORY --reps 1000 --seed 314

A group is study, condition, site and held-out scaffold fold. The comparison
assumes fixed input files and identical scaffold membership. Lowering the
positive threshold from 4 to 2 adds candidates and never removes any.
Consequently equal panel sizes within a common group imply the same candidates
and labels under this pipeline. Group files alone cannot verify compound IDs.
Intervals are pointwise paired protein-bootstrap percentile intervals, conditional
on the trained models. No resampling of studies, training folds or model seeds.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("work")
FILE = "reference_314_groups_local.csv.gz"
KEYS = ["study_id", "condition_id", "site_id", "fold"]
STUDIES = {"CysLENS_2026": "Singh", "Gygi2021": "Kuljanin", "Gygi2024": "Yang"}
# groups, groups with hits, mean Success@5 in percent for D and DWE
EXPECTED = {
    4: {"CysLENS_2026": (11009,1452,4.691616,5.730160),
        "Gygi2021": (26784,2839,6.039053,6.068922),
        "Gygi2024": (9239,417,3.582639,3.550168)},
    2: {"CysLENS_2026": (69159,16263,6.454137,6.233703),
        "Gygi2021": (143979,45678,11.033554,11.536983),
        "Gygi2024": (51009,3875,5.557516,6.024427)}
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_groups(path, threshold):
    cols = KEYS + ["protein","n","hits","D","DWE"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing local group file {path}. Use --cr{threshold} with the full .csv.gz path.")
    t = pd.read_csv(path, usecols=cols, keep_default_na=False,
                    dtype={k:str for k in KEYS[:3]+["protein"]})
    require(not t.duplicated(KEYS).any(), "Duplicate screening groups")
    require(not t[KEYS[:3]+["protein"]].eq("").any().any(), "Empty identifiers")
    for col in ["n","hits","fold","D","DWE"]:
        t[col] = pd.to_numeric(t[col],errors="raise")
        require(np.isfinite(t[col]).all(), f"Nonfinite {col}")
    require((t[["fold","n","hits"]] % 1 == 0).all().all(), "Fractional fold or count")
    require(t.n.ge(25).all() and t.hits.between(0,t.n).all(), "Unexpected group size or hits")
    for arm in ["D","DWE"]:
        require(t[arm].between(0,1).all() and t.loc[t.hits.eq(0),arm].eq(0).all(), "Invalid Success@5")
    require(set(t.study_id)==set(STUDIES), "Unexpected studies")
    for study, x in t.groupby("study_id"):
        ng, nh, d, dwe = EXPECTED[threshold][study]
        require(set(x.fold)==set(range(5)) and (len(x), x.hits.gt(0).sum())==(ng,nh)
                and np.allclose(100*x[["D","DWE"]].mean(),[d,dwe],atol=1e-6,rtol=0),
                f"CR{threshold} file does not match the uploaded results for {study}")
    return t


def match(cr4, cr2):
    g = cr2.merge(cr4, how="outer", on=KEYS, suffixes=("_2","_4"),
                  validate="one_to_one", indicator=True)
    require(not g._merge.eq("right_only").any(), "Some original groups are missing at CR2")
    g["common"] = g._merge.eq("both")
    both = g[g.common]
    require((both.protein_2==both.protein_4).all(), "Protein IDs changed")
    added = both.n_2-both.n_4
    require(added.ge(0).all() and added.eq(both.hits_2-both.hits_4).all(),
            "Group counts violate nested thresholds. Check folds and input files.")
    g["same"] = g.common & g.n_2.eq(g.n_4)
    return g


def summarize(x, section, study, reps, seed):
    # Simultaneous protein draws preserve all paired measurements and group weights.
    data = pd.DataFrame({"weight":np.ones(len(x)), "gain2":100*(x.DWE_2-x.D_2)})
    rec = dict(study=study, subset=section, groups=len(x), proteins=x.protein_2.nunique())
    for t in ([2,4] if x.common.all() else [2]):
        rec[f"D_CR{t}_pct"] = 100*x[f"D_{t}"].mean()
        rec[f"DWE_CR{t}_pct"] = 100*x[f"DWE_{t}"].mean()
        rec[f"hit_groups_CR{t}"] = int(x[f"hits_{t}"].gt(0).sum())
    if x.common.all():
        data["gain4"] = 100*(x.DWE_4-x.D_4)
        data["change_2_minus_4"] = data.gain2-data.gain4
    sums = data.groupby(x.protein_2,sort=True).sum().to_numpy()
    n = len(sums)
    if n > 1:
        rng = np.random.default_rng(seed)
        estimates = np.empty((reps, sums.shape[1]-1))
        for i in range(0,reps,32):
            v = sums[rng.integers(n, size=(min(32,reps-i),n))].sum(axis=1)
            estimates[i:i+len(v)] = v[:,1:]/v[:,0,None]
        lo,hi = np.quantile(estimates,[.025,.975],axis=0)
    for j,k in enumerate(data.columns[1:]):
        rec[k+"_pp"]=data[k].mean()
        rec[k+"_lo_pp"]=lo[j] if n>1 else np.nan
        rec[k+"_hi_pp"]=hi[j] if n>1 else np.nan
    return rec


def analyze(g,reps,seed):
    out=[]
    for section, part in [
            ("all_CR2",g), ("common",g[g.common]), ("new_CR2",g[~g.common]),
            ("common_no_added_candidates",g[g.same]),
            ("common_expanded_panel",g[g.common & ~g.same])]:
        for study,x in [("ALL",part)]+[(STUDIES[s],z) for s,z in part.groupby("study_id")]:
            if len(x):
                out.append(summarize(x,section,study,reps,seed))
    return pd.DataFrame(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cr4",type=Path,default=ROOT/"v5"/"controls"/FILE)
    p.add_argument("--cr2",type=Path,default=ROOT/"v5"/"cr2"/FILE)
    p.add_argument("--out",type=Path,default=ROOT/"threshold_comparison_v1")
    p.add_argument("--reps",type=int,default=1000)
    p.add_argument("--seed",type=int,default=314)
    a=p.parse_args()
    require(a.reps>=1000,"Use at least 1000 bootstrap replicates")
    g=match(read_groups(a.cr4,4),read_groups(a.cr2,2))
    print("Matched groups",int(g.common.sum()),"New groups",int((~g.common).sum()),flush=True)
    result=analyze(g,a.reps,a.seed)
    result["reps"]=a.reps
    result["seed"]=a.seed
    a.out.mkdir(parents=True,exist_ok=True)
    dst=a.out/"threshold_matched_groups.csv"
    if dst.exists():
        raise FileExistsError(f"{dst} already exists. Use --out with a new directory.")
    result.to_csv(dst,index=False)
    print(result[["study","subset","groups","gain4_pp","gain2_pp","change_2_minus_4_pp",
                  "change_2_minus_4_lo_pp","change_2_minus_4_hi_pp"]].round(4).to_string(index=False))
    print("Saved",dst)


if __name__=="__main__":
    main()

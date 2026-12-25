"""Paired Success@5 contrasts for CysV4 controls and rank. No refitting.
Spyder: %run compare_objectives.py
Optional: --root work/v5
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

KEY = ["study_id", "condition_id", "site_id", "fold"]
MODELS = ["D", "DWE"]

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def read_run(folder):
    df = pd.read_csv(folder / "reference_314_groups_local.csv.gz", keep_default_na=False)
    require(not df.duplicated(KEY).any(), f"Duplicate screening group in {folder}")
    require(set(df.fold)==set(range(5)), "Expected five folds")
    require((df.n>=25).all() and df.hits.between(0,df.n).all(), "Invalid candidate counts")
    require(df[MODELS].ge(0).all().all() and df[MODELS].le(1).all().all(), "Invalid success")
    require(df.protein.ne("").all(), "Missing protein")
    return df.set_index(KEY).sort_index()

def summarize(d, label, reps, seed):
    # One draw samples proteins with replacement and retains all their groups.
    cols = ["D_difference", "DWE_difference", "interaction"]
    by = d.groupby("protein",sort=True)
    sums = by[cols].sum().to_numpy(dtype=float)
    counts = by.size().to_numpy()
    rng = np.random.default_rng(seed)
    draws = np.empty((reps,3))
    for j in range(0,reps,100):
        ix = rng.integers(len(counts),size=(min(100,reps-j),len(counts)))
        draws[j:j+len(ix)] = 100*sums[ix].sum(axis=1)/counts[ix].sum(axis=1)[:,None]
    lo,hi = np.quantile(draws,[.025,.975],axis=0)
    names = ["LambdaRank minus binary for D","LambdaRank minus binary for DWE",
             "DWE gain over D in LambdaRank minus that in binary"]
    for i,col in enumerate(cols):
        yield dict(study=label,groups=len(d),proteins=len(counts),contrast=names[i],
                   delta_pp=100*d[col].mean(),low_pp=lo[i],high_pp=hi[i],reps=reps,seed=seed)

def main(root,reps=5000,seed=314):
    dirs = [root/"controls",root/"rank"]
    for f in range(5):
        hashes = [json.loads((p/f"reference_314_{f}_{m}.json").read_text())["order"]
                  for p in dirs for m in MODELS]
        require(len(set(hashes))==1 and bool(hashes[0]),f"Candidate order or labels differ in fold {f}")
    b,r = map(read_run,dirs)
    require(b.index.equals(r.index) and len(b)==47032,"Unexpected or unmatched group keys")
    for c in ["protein","n","hits"]:
        require(b[c].equals(r[c]),"Mismatched "+c)
    for folder,frame in zip(dirs,[b,r]):
        ref = pd.read_csv(folder/"comparisons.csv").query("study=='ALL' and baseline=='D' and candidate=='DWE'")
        require(len(ref)==1 and np.allclose(100*frame[MODELS].mean().values,
                ref[["baseline_pct","candidate_pct"]].values[0],atol=1e-7,rtol=0),"Summary mismatch")
    d=b[["protein"]].copy()
    for m in MODELS:
        d[m+"_difference"]=r[m]-b[m]
    d["interaction"]=d.DWE_difference-d.D_difference
    rows=list(summarize(d,"ALL",reps,seed))
    for study,part in d.groupby(level="study_id"):
        rows.extend(summarize(part,study,reps,seed))
    result=pd.DataFrame(rows)
    path=root/"paired_objectives.csv"
    result.to_csv(path,index=False)
    print(result.round(5).to_string(index=False))
    print("Saved",path)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("work/v5"))
    main(p.parse_args().root)

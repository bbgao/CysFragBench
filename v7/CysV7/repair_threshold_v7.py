"""Recompute fixed-panel results from existing CysV7 scores. No fitting or editing.
In Spyder save this script anywhere and run
%run repair_threshold_v7.py
Optional --run D:/cysteine/CysInteraction_AF/review_v7
Uses only numpy, pandas and stdlib. Requires cache and reports/threshold.
The new ZIP contains paired estimates, counts and an audit, no individual predictions.
"""
from pathlib import Path
from math import comb
import argparse,hashlib,json
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
KEY=["study_id","condition_id","site_id"]
keys=["fold",*KEY]
arms=["D","DWE","B_D","B_DWE"]
def check(flag,msg):
    if not flag: raise ValueError(msg)
def load(p):
    return json.loads(p.read_text(encoding="utf8"))
def sha(p):
    with p.open("rb") as a: return hashlib.file_digest(a,"sha256").hexdigest()
def verify(p):
    meta=load(p.with_suffix(".json"))
    check(meta["sha"]==sha(p),f"Invalid file {p}")
    return meta
def read_fold(root,f):
    print("Checking fold",f,flush=True)
    p=root/"cache"/f"f{f}_panel.csv.gz"
    order=verify(p)["order"]
    x=pd.read_csv(p,keep_default_na=False,dtype={k:"category" for k in KEY+["protein"]})
    check(x.fold.eq(f).all() and x.prior.gt(0).all(),"Wrong fold or missing prior")
    check(x.y.isin([0,1]).all() and x.hit2.isin([0,1]).all() and x.y.le(x.hit2).all(),"Invalid labels")
    check(not x.duplicated(keys+["chem_row"]).any(),"Duplicate candidate")
    for arm in arms:
        p=root/"cache"/f"f{f}_{arm}.npz"
        m=verify(p)
        check((m["order"],m["fold"],m["arm"])==(order,f,arm),"Score alignment mismatch")
        with np.load(p,allow_pickle=False) as z: x[arm]=z["score"]
    return x
def top(y, s):
    # Hypergeometric tie expectation at the fifth position.
    if not y.any():
        return 0.0
    cut = np.partition(s, -5)[-5]
    above = s > cut
    if y[above].any():
        return 1.0
    tied = s == cut
    k = 5 - int(above.sum())
    n = int(tied.sum())
    return 1 - comb(n - int(y[tied].sum()), k) / comb(n, k)


def chance(n, h):
    return 1 - comb(int(n - h), 5) / comb(int(n), 5)


def select(t, strict=False, warhead=None):
    if strict:
        t = t.loc[t.strict]
    if warhead:
        t = t.loc[t[warhead].eq(1)]
    keep = t.groupby(keys, observed=True, sort=False).y.transform("size").ge(25)
    return (
        t.loc[keep]
        .sort_values(keys + ["chem_row"], kind="stable")
        .reset_index(drop=True)
    )


def grouped(t, arms, label="y"):
    # Construct contiguous groups and align scores by row offset.
    check(not t.empty, "Empty candidate set")
    start = np.flatnonzero(~t.duplicated(keys).to_numpy())
    end = np.r_[start[1:], len(t)]
    n = end - start
    g = t.iloc[start][
        keys + ["protein", "prior"] + [x for x in t if x.startswith("mask_")]
    ].reset_index(drop=True)
    check(
        (n >= 25).all()
        and np.array_equal(np.repeat(g.site_id.to_numpy(), n), t.site_id.to_numpy()),
        "Invalid group order",
    )
    y = t[label].to_numpy(dtype=np.int8)
    h = np.add.reduceat(y, start, dtype=np.int64)
    g["n"] = n
    g["hits"] = h
    g["random"] = [chance(i, j) for i, j in zip(n, h)]
    for u in arms:
        s = t[u].to_numpy()
        check(np.isfinite(s).all(), "Missing scores")
        x = np.zeros(len(n))
        for i in np.flatnonzero(h):
            x[i] = top(y[start[i] : end[i]], s[start[i] : end[i]])
        g[u] = x
    return g


def scopes(g):
    if len(g):
        yield "ALL", g
        for study, x in g.groupby("study_id", observed=True, sort=True):
            yield study, x


def contrasts(g, pairs, reps, **tags):
    out = []
    cols = list(dict.fromkeys(v for pair in pairs for v in pair))
    for study, x in scopes(g):
        b = x.groupby("protein", observed=True, sort=True)
        sums = b[cols].sum().to_numpy(float)
        sizes = b.size().to_numpy()
        m = len(sizes)
        means = x[cols].mean().to_numpy() * 100
        rng = np.random.default_rng(314)
        draws = np.full((reps, len(cols)), np.nan)
        if m > 1:
            for i in range(0, reps, 32):
                ix = rng.integers(0, m, size=(min(32, reps - i), m))
                draws[i : i + len(ix)] = (
                    100 * sums[ix].sum(1) / sizes[ix].sum(1)[:, None]
                )
        for base, cand in pairs:
            i, j = cols.index(base), cols.index(cand)
            low, high = np.quantile(draws[:, j] - draws[:, i], [0.025, 0.975])
            out.append(
                dict(
                    **tags,
                    study=study,
                    groups=len(x),
                    sites=x.site_id.nunique(),
                    proteins=m,
                    candidates=x.n.sum(),
                    baseline=base,
                    candidate=cand,
                    baseline_pct=means[i],
                    candidate_pct=means[j],
                    delta_pp=means[j] - means[i],
                    low_pp=low,
                    high_pp=high,
                    reps=reps,
                )
            )
    return out


def threshold(t, arms, reps):
    # A/B have strict training, C/D have broader training. Same rows and site priors.
    strict_scores = grouped(t, arms, "y")
    x = strict_scores.drop(columns=["B_D","B_DWE"]).copy()
    y = grouped(t, arms, "hit2")
    check(
        x[keys + ["n"]].equals(y[keys + ["n"]]) and (y.hits >= x.hits).all(),
        "Threshold panel changed",
    )
    x["hits2"] = y.hits
    x["random_CR2"] = y.random
    pairs = []
    for letter, src, prefix in [
        ("A", x, ""),
        ("B", y, ""),
        ("C", strict_scores, "B_"),
        ("D", y, "B_"),
    ]:
        for arm in ["D", "DWE"]:
            x[letter + "_" + arm] = src[prefix + arm]
        x[letter + "_gain"] = x[letter + "_DWE"] - x[letter + "_D"]
        pairs.append((letter + "_D", letter + "_DWE"))
    for arm in ["D", "DWE"]:
        check(x["C_"+arm].equals(strict_scores["B_"+arm]), "Train2/test4 mismatch")
        check((x["C_"+arm] <= x["D_"+arm]+1e-12).all(), "Training CR2 labels not nested")
        check((x["A_"+arm] <= x["B_"+arm]+1e-12).all(), "Training CR4 labels not nested")
    for first, second in [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]:
        for arm in ["D", "DWE", "gain"]:
            pairs.append((first + "_" + arm, second + "_" + arm))
    x["fit_effect_CR4"] = x.C_gain - x.A_gain
    x["fit_effect_CR2"] = x.D_gain - x.B_gain
    pairs.extend(
        [
            ("fit_effect_CR4", "fit_effect_CR2"),
            ("random", "A_D"),
            ("random_CR2", "B_D"),
            ("random_CR2", "D_D"),
        ]
    )
    rows = contrasts(x, pairs, reps, panel="III")
    return x, rows



def test():
    # A single broad-only event wins in strict-trained rankings. Broad-trained
    # rankings miss it. B and C must differ for both arms.
    t=pd.DataFrame(dict(fold=0,study_id="toy",condition_id="q",site_id="X:1",
        protein="X",prior=1,chem_row=range(25),y=[0]*24+[1],hit2=[1]+[0]*23+[1]))
    for arm in arms: t[arm]=-(t.chem_row-(10 if arm.startswith("B_") else 0)).abs()
    g,_=threshold(t,arms,100)
    for u in ["D","DWE"]:
        check([g.at[0,k+"_"+u] for k in "ABCD"]==[0,1,0,0],"Failed threshold test")
    print("Passed threshold test",flush=True)
def main(root):
    folder=root/"reports"/"threshold"
    meta=load(folder/"complete.json")
    check(meta["folds"]==list(range(5)) and not meta["preview"],"Full run expected")
    for k,v in meta["files"].items():
        check(sha(folder/(k+".csv"))==v,"Old report changed")
    data=pd.concat([read_fold(root,f) for f in range(5)],ignore_index=True)
    t=select(data)
    check(len(t)==len(data)==3702788,"Expected 3,702,788 eligible candidates")
    del data
    print("Ranking cached candidates and resampling proteins",flush=True)
    g,rows=threshold(t,arms,meta["reps"])
    check((len(g),g.hits.sum(),g.hits2.sum())==(58574,16393,111802),"Cohort mismatch")
    df=pd.DataFrame(rows)
    old=pd.read_csv(folder/"paired.csv")
    mask=~df.baseline.str.startswith(("C_","fit_effect")) & ~df.candidate.str.startswith(("C_","fit_effect"))
    # Compare on keys, independently of row order.
    idx=["study","baseline","candidate"]
    left=df[mask].set_index(idx)
    right=old.set_index(idx).loc[left.index]
    for col in ["groups","candidates","baseline_pct","candidate_pct","delta_pp","low_pp","high_pp"]:
        check(np.allclose(left[col],right[col],rtol=0,atol=1e-7),"Mismatch with unaffected estimates: "+col)
    # Check C directly by stable sorting each strict-hit group, independent of table assembly.
    for model in ["D","DWE"]:
        scores=t["B_"+model].to_numpy()
        labels=t.y.to_numpy()
        stops=g.n.cumsum().to_numpy()
        for i in np.flatnonzero(g.hits.to_numpy()):
            sl=slice(stops[i]-g.n.iat[i],stops[i])
            s,y=scores[sl],labels[sl]
            cutoff=np.sort(s)[-5]
            best=s[y==1].max()
            if best!=cutoff: val=float(best>cutoff)
            else:
                q=int((s==cutoff).sum())
                h=int(((s==cutoff)&(y==1)).sum())
                places=5-int((s>cutoff).sum())
                val=1-comb(q-h,places)/comb(q,places)
            check(abs(g.at[i,"C_"+model]-val)<1e-10,"Direct check failed")
    print(df.query("study=='ALL'").round(5).to_string(index=False))
    out=root/"threshold_v7_corrected.zip"
    tmp=out.with_suffix(".partial")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        z.writestr("paired.csv",df.to_csv(index=False))
        z.write(folder/"coverage.csv","coverage.csv")
        z.writestr("audit.txt","Train/evaluate CR cutoffs A 4/4, B 4/2, C 2/4, D 2/2. All 5 folds and score hashes verified. Unaffected estimates agree. Cell C passes direct check. Original paired SHA256 "+sha(folder/"paired.csv"))
    tmp.replace(out)
    print("Saved",out)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("D:/cysteine/CysInteraction_AF/review_v7"))
    parser.add_argument("--selftest",action="store_true")
    a=parser.parse_args()
    test()
    if not a.selftest: main(a.run)

"""Verify archived group counts and gains without source screens or fitted models."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
R=HERE.parent/"results/v5"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def main():
    folds=pd.read_csv(HERE/"folds.csv")
    check(len(folds)==folds.compound_id.nunique()==1226,"Registry")
    for key in ["reference","split_101","split_202","split_303"]:
        check(set(folds[key])==set(range(5)) and folds.groupby("scaffold")[key].nunique().max()==1,key)
    t=pd.read_csv(R/"threshold_matched_groups.csv").set_index(["subset","study"],verify_integrity=True)
    for name in ["linear","rank","tuned","controls","butina","cr2_verified"]:
        d=pd.read_csv(R/(name+".csv"))
        check(np.allclose(d.delta_pp,d.candidate_pct-d.baseline_pct),name)
        x=d.query("baseline=='D' and candidate=='DWE'").set_index("study")
        studies=x.drop("ALL")
        check(studies.groups.sum()==x.loc["ALL","groups"] and np.isclose(
            np.average(studies.delta_pp,weights=studies.groups),x.loc["ALL","delta_pp"]),name)
        if name in ["controls","cr2_verified"]:
            k,sub=("4","common") if name=="controls" else ("2","all_CR2")
            for s,row in x.iterrows():
                y=t.loc[sub,{"CysLENS_2026":"Singh","Gygi2021":"Kuljanin","Gygi2024":"Yang","ALL":"ALL"}[s]]
                check(row.groups==y.groups and np.isclose(row.delta_pp,y["gain"+k+"_pp"]),s)
    for s in t.index.get_level_values(1).unique():
        for group,parts in [("common",["common_expanded_panel","common_no_added_candidates"]),
                            ("all_CR2",["common","new_CR2"])]:
            y=t.loc[group,s]
            x=t.xs(s,level=1).loc[parts]
            check(x.groups.sum()==y.groups,group)
            for col in ["gain2_pp"] + (["gain4_pp","change_2_minus_4_pp"] if group=="common" else []):
                check(np.isclose(np.average(x[col],weights=x.groups),y[col]),col)
    g=pd.read_csv(R/"grid12.csv")
    check(len(g)==12 and g.groupby(["split_seed","model_seed"]).size().eq(1).all()
          and g.split_seed.nunique()==4 and g.model_seed.nunique()==3,"Grid")
    z=pd.read_csv(R/"threshold_audit.csv").set_index("study")
    check(z.mismatches.eq(0).all() and (z.cr4_hits+z.added_2_to_lt4==z.actual_hits).all()
          and z.loc["ALL","actual_hits"]==261972,"Labels")
    a=t.xs("ALL",level=1)
    v=a.groups*a.change_2_minus_4_pp
    print("Matched checks passed. Share of net change from expanded groups",round(100*v.common_expanded_panel/v.common,2),"%")
    print("Mean over twelve runs (percentage points)",round(g.delta_pp.mean(),4))


if __name__=="__main__":
    main()

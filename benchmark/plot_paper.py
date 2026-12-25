"""Draw both main figures from archived summaries. No screen files required."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "work" / "figures_v5"
INK, GREEN, GREY = "#1C3955", "#00776F", "#627589"


def save(fig,n):
    OUT.mkdir(exist_ok=True, parents=True)
    for ext in ["pdf","png"]:
        fig.savefig(OUT / f"Figure_{n}.{ext}", dpi=340, facecolor="white")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size":10,"text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False})
    m=pd.read_csv(R/"Additional_files"/"Additional file 5.csv").set_index("arm")
    y=[2,1,0]
    vals=1000*m.loc[["random","physchem16__fragment","physchem16__window_esm"],"fraction_ge1"]
    fig,ax=plt.subplots(figsize=(7.3,2.25))
    fig.subplots_adjust(left=.368,right=.965,bottom=.27,top=.93)
    ax.barh(y,vals,color=[GREY,INK,GREEN],height=.56)
    for pos,v in zip(y,vals):
        ax.text(v+1,pos,f"{v:.1f}",va="center",weight="bold")
    ax.set_yticks(y,["Random selection","Chemistry and assay","Chemistry, assay and sequence"])
    ax.tick_params(length=0,pad=6)
    ax.set_xlim(0,64)
    ax.set_xticks(range(0,61,10))
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#DCE5EC")
    ax.set_xlabel("Successful lists per 1,000 screening groups",labelpad=6)
    save(fig,1)

    z=pd.read_csv(R/"v5"/"threshold_matched_groups.csv").query("subset=='common'").set_index("study")
    fig,ax=plt.subplots(figsize=(7.3,2.96))
    fig.subplots_adjust(left=.16,right=.96,bottom=.21,top=.81)
    ax.axvline(0,color=GREY,lw=1.2)
    for i,name in enumerate(["Yang","Kuljanin","Singh","ALL"]):
        for k,off,c,mark in [(4,.135,INK,"o"),(2,-.135,GREEN,"s")]:
            row=z.loc[name]
            val,lo,hi=[row[f"gain{k}{mid}_pp"] for mid in ["","_lo","_hi"]]
            ax.errorbar(val,i+off,xerr=[[val-lo],[hi-val]],color=c,fmt=mark,
                        lw=1.6,ms=6,capsize=2.4,label=f"CR ≥ {k}" if i==0 else None)
    ax.set_yticks(range(4),["Yang","Kuljanin","Singh","Pooled"])
    ax.tick_params(length=0,pad=5)
    ax.set_xlim(-1.4,2.05)
    ax.set_ylim(-.5,3.5)
    ax.set_xticks([-1,-.5,0,.5,1,1.5,2])
    ax.grid(axis="x",color="#E1E9EE",lw=.65)
    ax.legend(loc="lower center",bbox_to_anchor=(.46,1.01),ncol=2,frameon=False)
    ax.set_xlabel("Change in Success@5 from adding sequence (percentage points)",labelpad=6)
    save(fig,2)


if __name__=="__main__":
    main()

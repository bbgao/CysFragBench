"""Run beside threshold_matched_groups.csv, or pass the CSV path as the first argument.
Requires pandas and matplotlib. Produces a vector PDF beside the CSV.
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd


def render(source):
    data = pd.read_csv(source).set_index(["subset","study"],verify_integrity=True)
    ink,muted,teal,orange = '#122F43','#425B6A','#006E70','#A84113'
    with plt.rc_context({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':9}):
        fig=plt.figure(figsize=(9.55,6.45))
        ax=fig.add_axes([0,0,1,1])
        ax.set(xlim=(0,100),ylim=(0,100))
        ax.axis("off")
        def text(x,y,s,size=9,weight="normal",align="left",color=ink):
            ax.text(x,y,s,ha=align,va="center",fontsize=size,fontweight=weight,color=color)
        def num(v):
            return (f"{v:+.3f}" if abs(v)>.0005 else "0.000").replace("-","−")
        def coord(value):
            return 43.8+(value+6.6)*2.60
        text(2.4,96,"How the engagement threshold changes the gain from site features",14,"bold")
        text(2.4,91.6,"Gain is the difference in Success@5 between the model with sequence window and ESM-2 and the chemistry–assay control.",8.8,color=muted)
        for x,s,h in [(2.4,"Study","left"),(20.5,"Groups","right"),(30.7,"CR ≥ 4","right"),(40.5,"CR ≥ 2","right"),(60.2,"Change in gain","center"),(87.7,"Change [95% CI]","center")]:
            text(x,85.9,s,9,"bold",h)
        for x in (30.7,40.5):
            text(x,82.6,"Gain (pp)",8,align="right",color=muted)
        text(60.2,82.6,"CR ≥ 2 minus CR ≥ 4 (pp)",8,align="center",color=muted)
        for tick in [-6,-4,-2,0,2,4]:
            text(coord(tick),79.5,str(tick).replace("-","−"),7.8,align='center',color=muted)
        for (key,title),top in zip([("common","A    All matched screening groups"),
                                   ("common_no_added_candidates","B    Matched groups with no added candidates"),
                                   ("common_expanded_panel","C    Matched groups with added candidates")],[76,54,32]):
            ax.add_patch(Rectangle((2,top-2),96,4,color='#E5EFF2',lw=0))
            text(2.5,top,title,9.4,"bold")
            for tick in [-6,-4,-2,0,2,4]:
                ax.plot([coord(tick)]*2,[top-19,top-2.5],color=('#637C8A' if tick==0 else '#DCE4E8'),lw=(.9 if tick==0 else .5),zorder=1)
            for i,study in enumerate(['ALL','Singh','Kuljanin','Yang']):
                r=data.loc[key,study]
                y=top-4.8-i*4.15
                w="bold" if i==0 else "normal"
                text(2.5,y,"Pooled" if i==0 else study,9,w)
                text(20.5,y,f"{int(r.groups):,}",8.9,w,"right")
                text(30.7,y,num(r.gain4_pp),8.9,w,"right")
                text(40.5,y,num(r.gain2_pp),8.9,w,"right")
                v,lo,hi=r.change_2_minus_4_pp,r.change_2_minus_4_lo_pp,r.change_2_minus_4_hi_pp
                if not (abs(v-r.gain2_pp+r.gain4_pp)<1e-8 and -6.6<=lo<=v<=hi<=5.6):
                    raise ValueError("Check the input values and figure range")
                c=teal if lo>0 else orange if hi<0 else muted
                ax.plot([coord(lo),coord(hi)],[y,y],lw=1.65,color=c,solid_capstyle='round')
                ax.plot(coord(v),y,marker="D" if i==0 else "o",ms=5 if i==0 else 4.6,color=c)
                text(97.8,y,f"{num(v)} [{num(lo)}, {num(hi)}]",8.55,w,"right",c)
        ax.plot([2,98],[11.6]*2,color='#B8CCD2',lw=.8)
        text(2.4,9,"CR = competition ratio. pp = percentage points. Intervals use 1,000 paired bootstrap samples of proteins, conditional on the fitted models.",8.25,color=muted)
        text(2.4,5.9,"Groups match on study, assay condition, cysteine and scaffold fold. Panel membership is inferred from candidate counts under nested cutoffs.",8.25,color=muted)
        text(2.4,2.8,"All added candidates have 2 ≤ CR < 4 and count as hits at CR ≥ 2. Panels B and C describe subgroups defined using held-out measurements.",8.25,color=muted)
        dest=source.with_name("CysFragBench_threshold_sensitivity.pdf")
        fig.savefig(dest,metadata={"Title":"Threshold sensitivity of the gain in Success@5"})
        plt.close(fig)
        print(dest)


if __name__=="__main__":
    render(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("threshold_matched_groups.csv"))

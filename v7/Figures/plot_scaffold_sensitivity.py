"""Spyder %run plot_scaffold_sensitivity.py (matplotlib only).
Embedded rows from Cysteine_fragment_support_v6.zip, grid12.csv and Supplementary Table 24.
Split, effects at learner seeds 314/701/702, original N, then for each cutoff
(0.60 and 0.50) retained N, before on retained groups, after, lower, upper.
Effects in percentage points. Intervals apply to the filtered gain only.
"""
import matplotlib.pyplot as plt
from pathlib import Path
data = [
    (314, [0.2537279583, 0.1607061859, 0.1715144299], 47032, [43038, 0.280759638769, 0.461994826278, 0.338118319048, 0.585975412212], [15909, 0.66524189662, 0.514383891717, 0.325653551139, 0.710829422661]),
    (101, [0.3531232514, 0.2088070093424852, 0.2741831523625357], 47061, [43449, 0.403193015566, 0.415813175601, 0.283884372952, 0.563696713109], [16764, 0.723276067764, 0.271414936769, 0.0844007242619, 0.484641380942]),
    (202, [0.4583529211, 0.2471615596108103, 0.2747980682935171], 46798, [42852, 0.520395780827, 0.524674072, 0.378873754763, 0.670469708], [15492, 1.06936913676, 0.124257681384, -0.0668020633546, 0.321837726281]),
    (303, [0.5160378571, 0.3970208270880615, 0.3026280102208334], 46702, [43252, 0.539859428466, 0.495930824008, 0.363444535607, 0.636006702936], [16540, 1.24345022168, 0.14207980653, -0.0287953728205, 0.325786072883]),
]
plt.rcParams.update({'font.size':8.2,'pdf.fonttype':42})
fig=plt.figure(figsize=(7.2,3.04))
ink='#142f46';teal='#00796e';blue='#245583'
a=fig.add_axes([.108,.245,.276,.535])
a.set(xlim=(-.5,2.5),ylim=(-.5,3.5));a.axis('off')
def title(x,text):
    fig.text(x,.93,text,weight='bold',color=ink,fontsize=9.2)
title(.01,'A   Scaffold and learner seeds')
title(.422,'B   Excluding candidates with close analogues')
fig.text(.013,.82,'Split',color=ink,weight='bold')
for j,k in enumerate([314,701,702]):
    a.text(j,3.78,str(k),color=ink,ha='center',weight='bold')
for i,(seed,vals,n,*_) in enumerate(data):
    y=3-i
    a.text(-.63,y,str(seed),ha='right',va='center',color=ink)
    for j,v in enumerate(vals):
        a.add_patch(plt.Rectangle((j-.5,y-.5),1,1,fc=plt.cm.Blues(v/.64),ec='white',lw=2))
        a.text(j,y,f'{v:.3f}',ha='center',va='center',color='white' if v>.35 else ink)
fig.text(.247,.155,'Learner seed',ha='center',color=ink)
for j,cut in enumerate(['0.60','0.50']):
    ax=fig.add_axes([.422+.30*j,.245,.21,.535])
    ax.set(xlim=(-.13,1.34),ylim=(-.5,3.5),yticks=[],xticks=[0,.5,1])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=ink)
    ax.text(.48,1.075,'Tanimoto ≥ '+cut,transform=ax.transAxes,ha='center',color=ink,weight='bold')
    ax.axvline(0,ls='--',lw=.8,color='#748692')
    for i,r in enumerate(data):
        n,b,v,l,h=r[j+3]; y=3-i
        ax.axhline(y-.49,color='#d8e1e6',lw=.55)
        ax.plot([b,v],[y+.12,y-.12],color='#859aa6',lw=1)
        ax.plot(b,y+.12,'o',mfc='white',mec=blue,ms=4.4,mew=1.1)
        ax.errorbar(v,y-.12,xerr=[[v-l],[h-v]],fmt='o',ms=4.5,capsize=2,color=teal,lw=1.2)
        ax.text(1.02,(y+.5)/4,f'{n/r[2]:.0%}',transform=ax.transAxes,va='center',color=ink)
leg=fig.add_axes([.42,.101,.57,.084]);leg.axis('off');leg.set(xlim=(0,1),ylim=(0,1))
for x,fc,ec,s in [(.02,'white',blue,'Before'),(.25,teal,teal,'After (95% CI)')]:
    leg.plot(x,.5,'o',ms=4.5,mec=ec,mfc=fc);leg.text(x+.03,.5,s,va='center',color=ink)
leg.text(.63,.5,'% groups retained',va='center',color=ink)
fig.text(.5,.029,'Gain in Success@5 with sequence features (percentage points)',ha='center',color=ink,weight='bold')
for ext in ['png','pdf']:
    fig.savefig(Path(__file__).with_name('Figure_3.'+ext),dpi=300)
plt.close(fig)

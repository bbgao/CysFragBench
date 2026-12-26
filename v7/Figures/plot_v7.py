"""Figures 2 and 4. Run with Python, matplotlib and pandas in the extracted supplement."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
out=Path(__file__).resolve().parent
def table(k):return pd.read_csv(out.parent/'Tables'/'Additional_files'/f'Additional file {k}.csv')
m=table(38);s=table(41);s=s[s.subset=='all'];t=table(48)
navy='#142f46'; teal='#00796e'; blue='#245583'; orange='#a34f1a'; light='#edf3f7'
plt.rcParams.update({'font.size':9,'text.color':navy,'xtick.color':navy,'pdf.fonttype':42})
def row(d,panel,study,b,c):
    x=d[(d.panel==panel)&(d.study==study)&(d.baseline==b)&(d.candidate==c)]
    assert len(x)==1
    return x.iloc[0]
def style(a,xl,xt,yl):
    a.set(yticks=[],xlim=xl,xticks=xt,ylim=yl); a.spines[:].set_visible(False)
    a.tick_params(length=0,pad=2,labelsize=8.3)
    a.axvline(0,ls=(0,(3,2)),lw=.9,color='#658094')
def forest(a,r,y,col,mark='o'):
    v=r.delta_pp
    a.errorbar(v,y,xerr=[[v-r.low_pp],[r.high_pp-v]],fmt=mark,color=col,ms=5,capsize=2,lw=1.3)
def save(fig,n):
    for suffix in ['pdf','png']:fig.savefig(out/f'Figure_{n}.{suffix}',dpi=400)
    plt.close(fig)
def num(x):return f'{x:+.3f}'.replace('-','−')
studies={'ALL':'Pooled','CysLENS_2026':'Singh','Gygi2021':'Kuljanin','Gygi2024':'Yang'}
fig=plt.figure(figsize=(7.5,4.45))
rows=[('Window vs control','D','DW'),('ESM-2 vs control','D','DE'),('Both vs window','DW','DWE'),('Both vs ESM-2','DE','DWE'),('Both vs site ID','CAT','DWE')]
ys=[10.3,9.3,8.3,7.3,6.3,4,3,2,1]
for j,(p,title,col) in enumerate([('I','Strict',blue),('III','All measured',teal)]):
    x=.302+.362*j
    a=fig.add_axes([x,.142,.235,.755]);style(a,(-.225,.56),[-.2,0,.2,.4],(.35,11.6))
    a.text(.62,1.054,title,transform=a.transAxes,weight='bold',color=col,ha='center',fontsize=10)
    specs=[(label,row(m,p,'ALL',b,c)) for label,b,c in rows]
    specs+=[(name,row(s,p,study,'shuffle_mean','DWE')) for study,name in studies.items()]
    for (label,r),y in zip(specs,ys):
        a.axhline(y-.49,color='#dae4ea',lw=.5)
        forest(a,r,y,col,['o','s'][j])
        a.text(1.415,y,num(r.delta_pp),transform=a.get_yaxis_transform(),ha='right',va='center',color=col,fontsize=8.8)
        if j==0:a.text(-1.19,y,label,transform=a.get_yaxis_transform(),va='center',fontsize=9.1)
    if j==0:
        for y,label in [(11.35,'A   Sequence features'),(5.12,'B   Correct vs reassigned')]:
            a.text(-1.24,y,label,transform=a.get_yaxis_transform(),weight='bold',va='center',fontsize=9.1)
fig.text(.5,.023,'Difference in Success@5 (percentage points)',ha='center',weight='bold',fontsize=9.5)
save(fig,2)
# Four combinations on the same candidates. Group rows by evaluation threshold.
fig=plt.figure(figsize=(7.5,4.94))
a=fig.add_axes([.47,.116,.406,.80])
style(a,(-.60,2.16),[-.5,0,.5,1,1.5,2],(.35,18.6))
def label(x,y,txt,**kwargs):
    a.text((x-.47)/.406,y,txt,transform=a.get_yaxis_transform(),va='center',**kwargs)
for x,txt in [(.007,'Screen'),(.192,'Train CR'),(.302,'Control'),(.409,'Sequence'),(.672,'Sequence − control'),(.949,'Δ (pp)')]:
    label(x,19,txt,weight='bold',ha='left' if x==.007 else 'center',fontsize=8.7)
for j,(cut,pair) in enumerate([(4,'AC'),(2,'BD')]):
    y=18.03-9.03*j
    a.add_patch(plt.Rectangle((-1.15,y-.44),2.45,.90,transform=a.get_yaxis_transform(),clip_on=False,fc='#deebf2',zorder=2))
    label(.007,y,f'Evaluation at CR ≥ {cut}',weight='bold',fontsize=9.4,zorder=3)
    for i,(study,name) in enumerate(studies.items()):
        if i%2==0:
            a.add_patch(plt.Rectangle((-1.15,y-2.43-2*i),2.45,1.98,transform=a.get_yaxis_transform(),clip_on=False,fc='#f3f7f9',zorder=-1))
        label(.007,y-1.45-2*i,name,fontsize=8.9,weight='bold' if i==0 else 'normal')
        for l,(k,col,mark) in enumerate(zip(pair,[blue,teal],['o','s'])):
            r=row(t,'III',study,k+'_D',k+'_DWE')
            assert r.groups==row(t,'III',study,'A_D','A_DWE').groups
            yi=y-.986-2*i-.925*l
            forest(a,r,yi,col,mark)
            for x,txt in [(.192,['≥ 4','≥ 2'][l]),(.302,f'{r.baseline_pct:.2f}%'),(.409,f'{r.candidate_pct:.2f}%'),(.949,num(r.delta_pp))]:
                label(x,yi,txt,fontsize=8.6,weight='bold' if i==0 else 'normal',ha='center',color=col if x in [.192,.949] else navy)
fig.text(.66,.018,'Difference in Success@5 (percentage points)',weight='bold',ha='center',fontsize=8.7)
save(fig,4)

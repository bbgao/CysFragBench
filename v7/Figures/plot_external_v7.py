"""Spyder: %run plot_external_v7.py
Requires matplotlib. Embedded aggregate values from the v6 supplement.
Outputs to the script folder. Group success requires >=1 hit among five.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
out=Path(__file__).resolve().parent
# Additional file 17: accession, cell line, available hits, top-five hits per arm
rows=[
('P24752 C126','HEK293T',8,3,3),
('P78417 C32','HEK293T',1,0,0),
('P78417 C32','Jurkat',1,0,0),
('Q86X76 C203','HEK293T',3,1,0),
('Q86X76 C203','Jurkat',4,1,1),
('Q9NQR4 C153','HEK293T',2,1,1),
('Q9NQR4 C153','Jurkat',4,1,2)]
# Additional file 11, frozen panel, strict and paper threshold
arms=[('PhysChem16',5,4,12,9),('ECFP4 + PhysChem16',2,7,8,11)]
assert [sum(x[i]>0 for x in rows) for i in [3,4]]==list(arms[0][1:3])
assert [sum(x[i] for x in rows) for i in [2,3,4]]==[23,7,7]
# Vinogradova: derive counts from KB_pair_summary.csv and performance.csv,
# CR4 unique_sites. Observed KB02 first = 18, predicted KB02 first = 16.
n,obs,pred,correct=28,18,16,12
tp=(correct+obs+pred-n)//2
cm=[[tp,obs-tp],[pred-tp,n-obs-pred+tp]]
assert sum(map(sum,cm))==28 and abs((cm[0][0]/18+cm[1][1]/10)/2-.4)<1e-8
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
fig=plt.figure(figsize=(7.15,6.2))
ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off')
ink='#142f46'; muted='#425a6b'; bg='#edf3f6'; teal='#00796e'; pale='#d6eee9'
def box(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y-h/2),w,h,color=c,lw=0))
def t(x,y,s,b=False,a='center',c=ink,z=8.6):
    ax.text(x,y,s,ha=a,va='center',color=c,fontsize=z,fontweight='bold' if b else 'normal')
def title(y,k,label):
    box(1,y,98,5.5,bg);t(3,y,k,True,'left',teal,11);t(8,y,label,True,'left',ink,10)
title(96,'A','Biggs   |   Strict hits recovered among the top five fragments')
for x,s in zip([3,26,50,70,89],['Cysteine','Cell line','Available hits','Control','+ Sequence']):
    t(x,90.6,s,True,'left' if x<45 else 'center')
for i,(site,line,h,a,b) in enumerate(rows):
    y=86.1-i*4.0
    if i==3:box(1,y,98,4.2,'#fff0d9')
    t(3,y,site,i==3,'left');t(26,y,line,False,'left');t(50,y,h)
    for x,v in [(70,a),(89,b)]:
        box(x-8,y,16,3.95,teal if v else bg)
        t(x,y,v,True,c='white' if v else muted)
ax.plot([1,99],[59.95]*2,color='#a9bdc9',lw=.7)
t(3,57.7,'Total hits',True,'left');t(50,57.7,23,True);t(70,57.7,7,True);t(89,57.7,7,True)
t(3,53.8,'Groups with ≥1 hit recovered',True,'left');t(70,53.8,'5 of 7',True);t(89,53.8,'4 of 7',True)
title(48.8,'B','Biggs   |   Groups with a hit among the top five')
for x,label in [(48,'Strict (CR ≥ 4)'),(82,'Published (CR ≥ 2)')]:
    t(x,43.7,label,True)
    t(x,39.7,'7 of 1,917 groups had hits' if x==48 else '22 of 1,921 groups had hits',c=muted,z=8)
    t(x-8,35.2,'Control',True,z=8);t(x+8,35.2,'+ Sequence',True,z=8)
t(3,35.2,'Fragment features',True,'left',z=8)
for i,(arm,*values) in enumerate(arms):
    y=30.9-i*4.4
    if not i:box(1,y,98,4.3,'#f2f7f9')
    t(3,y,arm,False,'left')
    for x,v in zip([40,56,74,90],values):t(x,y,v,True)
title(20.7,'C','Vinogradova   |   Primary sequence model at 28 cysteines')
for x,s in [(3,'Observed preference'),(37,'KB02 ranked first'),(60,'KB05 ranked first'),(86,'Balanced accuracy')]:
    t(x,15.25,s,True,'left' if x==3 else 'center',z=8)
for i,line in enumerate(cm):
    y=10.6-i*4.8
    t(3,y,['KB02  (18 sites)','KB05  (10 sites)'][i],a='left')
    for j,v in enumerate(line):
        x=[37,60][j];box(x-11.3,y,22.6,4.45,pale if i==j else bg);t(x,y,v,True)
t(86,10.5,'40%',True,z=11);t(86,5.8,'95% CI  21–60%',z=8)
for ext in ['pdf','png']:fig.savefig(out/('Figure_5.'+ext),dpi=300)
plt.close(fig)

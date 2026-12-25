"""Exploratory KB02 vs KB05 test. Run from the repository root.
Spyder: %run Vinogradova_validate.py
No training. Frozen eligibility from development only. Each site gets one vote.
Source: Vinogradova et al. Cell 2020, Fig 2B and Table S6 (10.1016/j.cell.2020.07.001).
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, json, sys, zipfile, hashlib
import numpy as np
import pandas as pd
import openpyxl

HERE=Path(__file__).resolve().parent
# Manual transcription of Fig 2B. Compare with source drawing before publication.
SMILES={'KB02':'COc1ccc2c(c1)CCCN2C(=O)CCl','KB05':'C=CC(=O)N(c1ccccc1)c1ccc(Br)cc1'}
SEED=314
REPS=5000

def require(ok,msg):
    if not ok: raise ValueError(msg)

def extract(root):
    pairs=pd.read_csv(root/'S6_audit'/'discordant_pairs.csv')
    pairs=pairs.loc[pairs.left.eq('KB02') & pairs.right.eq('KB05')].copy()
    require(pairs.groupby('high').size().to_dict()=={4:180,5:129},
            'Expected original unfiltered S6_audit for this workbook')
    require(not pairs.duplicated(['high','site_id','condition']).any(),'Duplicate comparison')
    require((pairs.low.eq(1.2)&pairs.dose_uM.eq(500)).all(),'Unexpected threshold or dose')
    wb=openpyxl.load_workbook(root/'mmc4.xlsx',read_only=True,data_only=True)
    rows={}
    try:
        wanted=set(pairs.excel_row)
        for i,row in enumerate(wb['Table S6_Master Table'].values,1):
            if i in wanted: rows[i]=row
    finally: wb.close()
    names={}
    for i in [24,25,28,29,32,33,36,37]:
        name='_'.join(['TMT' if i<32 else 'isoTOP','soluble' if (i-24)%8<4 else 'particulate',
                        'activated' if i%2 else 'control'])
        names[name]=i
    peptides=[]
    for r in pairs.itertuples():
        row=rows[r.excel_row]
        acc,pos=r.site_id.split(':')
        require(str(row[1])==acc and row[3]=='C'+pos and row[0].startswith(acc+'_'),
                f'S6 coordinate mismatch at {r.excel_row}')
        peptides.append(row[0].split('_',1)[1])
        i=names[r.condition]
        a,b=float(row[i]),float(row[i+2])
        win='KB02' if a>=r.high and 0<b<=1.2 else 'KB05' if b>=r.high and 0<a<=1.2 else ''
        require(win==r.winner and np.allclose([a,b],[r.R_left,r.R_right]),'S6 ratio mismatch')
    pairs['peptide']=peptides
    require(pairs.groupby(['high','site_id']).winner.nunique().max()==1,
            'Conflicting sites require separate handling')
    return pairs

def metrics(g,arms,scope,high):
    # An always-KB02 or always-KB05 ordering scores 0.5 on balanced accuracy.
    # Score equality receives half credit. Each bootstrap draw retains whole proteins.
    g=g.reset_index(drop=True)
    y=g.winner.eq('KB02').to_numpy()
    credit=np.column_stack([np.where(g[m]==0,.5,((g[m]>0)==y).astype(float)) for m in arms])
    n=len(g)
    p,codes=np.unique(g.protein,return_inverse=True)
    meta=dict(high=high,scope=scope,sites=n,proteins=len(p),KB02=int(y.sum()),KB05=int((~y).sum()))
    baselines=[arms.index(m.split('__')[0]+'__fragment') for m in arms]
    def balanced(w):
        a=w*y
        b=w*(~y)
        return (a@credit/a.sum(axis=1)[:,None]+b@credit/b.sum(axis=1)[:,None])/2
    point=np.full(len(arms),np.nan)
    lo=hi=dlo=dhi=point
    valid=0
    if y.any() and (~y).any():
        point=balanced(np.ones((1,n)))[0]
        rng=np.random.default_rng(SEED)
        weights=rng.multinomial(len(p),np.ones(len(p))/len(p),size=REPS)[:,codes]
        weights=weights[(weights[:,y].sum(axis=1)>0)&(weights[:,~y].sum(axis=1)>0)]
        valid=len(weights)
        # Suppress percentile intervals in sparse strata with many undefined draws.
        if valid>=.95*REPS and min(g.groupby('winner').protein.nunique())>=2:
            boot=balanced(weights)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            dlo,dhi=np.quantile(boot-boot[:,baselines],[.025,.975],axis=0)
    for j,m in enumerate(arms):
        yield dict(**meta,arm=m,ties=int(g[m].eq(0).sum()),accuracy=credit[:,j].mean(),
                   balanced_accuracy=point[j],low=lo[j],high_ci=hi[j],valid_boot=valid,
                   delta_vs_chem=point[j]-point[baselines[j]],delta_low=dlo[j],delta_high=dhi[j])

def run(args):
    sys.path.insert(0,str(HERE))
    import biggs as bg
    c=bg.c
    require(Path(bg.__file__).resolve().parent==HERE and Path(c.__file__).resolve().parent==HERE,
            'Restart Spyder and run beside your original biggs.py and cys_core.py')
    folder=args.root/'inputs'/'Vinogradova2020'
    models=args.root/'work'/'frozen_known_v1'
    plan=c.js(models/'plan.json')
    fasta,=[key for key in plan['inputs'] if '.fasta' in key.lower()]
    a=SimpleNamespace(models=models,merged=args.root/'work'/'prepare'/'03_merged',
                      fasta=args.root/'inputs'/fasta,jobs=args.jobs)
    print('Verifying the six frozen models, environment and input hashes',flush=True)
    cfg=bg.verify(a)
    require((cfg['high'],cfg['low'])==(4,1.2),'Unexpected development labels')
    prior=pd.read_csv(models/'known_sites.csv').set_index('site_id').prior
    require(prior.index.is_unique and prior.ge(1).all(),'Invalid prior table')
    print('Checking discordant pairs against original Table S6',flush=True)
    pairs=extract(folder)
    sites=pairs[['site_id','peptide','excel_row']].drop_duplicates().copy()
    require(sites.site_id.is_unique,'Duplicate S6 site')
    sites[['accession','position_1based']]=sites.site_id.str.split(':',expand=True)
    sites['protein']=sites.accession.str.replace(r'-\d+$','',regex=True)
    sites['prior']=sites.site_id.map(prior).fillna(0).astype(int)
    sites['single_C_peptide']=sites.peptide.str.count('C').eq(1)
    seq=c.fasta(a.fasta)
    sites['validation']=[c.validate(r,seq.get(r.accession,''),cfg['radius'])[0]
                         for r in sites.assign(motif='',protein_sequence='').itertuples()]
    chem=pd.DataFrame({'compound_id':list(SMILES),'smiles':list(SMILES.values())})
    chem[['canonical_isomeric_smiles','graph','scaffold']]=[bg.chemkeys(s) for s in chem.smiles]
    t=sites.merge(chem,how='cross')
    t=bg.overlap(a,chem,t)
    t['cell_line']='primary_human_T_cells'
    t['assay_system']='lysate'
    t['concentration_uM']=500.0
    t['incubation_min']=60.0
    seen=['seen_iso','seen_graph','seen_scaffold','seen_pair','seen_site_graph']
    flags=t.groupby('site_id')[seen].any()
    sites=sites.join(flags,on='site_id')
    sites['known_valid']=sites.prior.gt(0)&sites.validation.eq('valid')
    sites['eligible']=sites.known_valid & ~sites.seen_site_graph
    out=args.out or args.root/'work'/'KB_validation_v1'
    out.mkdir(parents=True,exist_ok=True)
    require(not any(out.iterdir()),'Use a new output folder via --out')
    sites.to_csv(out/'eligibility.csv',index=False)
    t.to_csv(out/'overlap.csv',index=False)
    print('All sites, known, known + validated, eligible:',len(sites),int(sites.prior.gt(0).sum()),
          int(sites.known_valid.sum()),int(sites.eligible.sum()),flush=True)
    detail=pairs.merge(sites,on=['site_id','excel_row','peptide'],validate='many_to_one')
    detail.to_csv(out/'conditions.csv',index=False)
    t=t[t.site_id.isin(sites.loc[sites.eligible,'site_id'])].copy().reset_index(drop=True)
    results=[]
    if len(t):
        print('Scoring both fragments per eligible site. Assay strata share the same model context.',flush=True)
        scores=bg.predict(a,chem,t)
        scores.to_csv(out/'scores.csv',index=False)
        wide=scores.set_index(['site_id','compound_id'])[bg.ARMS].unstack()
        margins=wide.xs('KB02',level=1,axis=1)-wide.xs('KB05',level=1,axis=1)
        for m in bg.ARMS:
            if m.endswith('__fragment'):
                require(margins[m].nunique()==1,'Unexpected site effect in chemistry control')
        d=detail[detail.eligible].join(margins,on='site_id')
        d.to_csv(out/'margins.csv',index=False)
        for h,sub in d.groupby('high'):
            unique=sub.drop_duplicates('site_id')
            panels=[('unique_sites',unique),('single_C_only',unique[unique.single_C_peptide])]
            panels.extend(list(sub.groupby('condition')))
            for label,g in panels:
                if len(g): results.extend(metrics(g,bg.ARMS,label,h))
    if results:
        table=pd.DataFrame(results)
        table.to_csv(out/'performance.csv',index=False)
        print(table.query("scope=='unique_sites'").round(4).to_string(index=False))
    else:
        print('No eligible pairs. Review eligibility.csv and overlap.csv.')
    receipt=dict(study='Vinogradova 2020 Fig 2B and Table S6',structures=SMILES,
                 unit='one site, consistent discordant direction',bootstrap_proteins=REPS,seed=SEED,
                 frozen=c.digest(models/'FROZEN.json'),source=c.digest(folder/'mmc4.xlsx'),
                 pairs=c.digest(folder/'S6_audit'/'discordant_pairs.csv'),script=c.digest(Path(__file__)),
                 context='primary human T cell lysate 500 uM 60 min. Platform, fraction and activation not modeled.',
                 criterion='prior>=1 and exact reference mapping and neither site-graph in merged observations')
    (out/'manifest.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    with zipfile.ZipFile(out/'KB_summary.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.suffix in ['.csv','.json']: z.write(p,p.name)
    print('Saved',out/'KB_summary.zip')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--out',type=Path)
    run(parser.parse_args())

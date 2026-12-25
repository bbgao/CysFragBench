"""Spyder: %run Vinogradova_audit.py --xlsx "inputs/Vinogradova2020/mmc4.xlsx"
Requires pandas and openpyxl. Optional --prior CSV with site_id (P42680:449)
containing ONLY validated previously engaged sites from development training.
Outputs are preliminary until FASTA, structure and training overlap audits.
"""
import argparse
from pathlib import Path
import pandas as pd
import openpyxl

def audit(source, out, prior=None):
    book = openpyxl.load_workbook(source, read_only=True, data_only=True)
    try:
        sheet = book.worksheets[6]
        print('Reading', sheet.title, flush=True)
        raw = pd.DataFrame(sheet.values)
    finally:
        book.close()
    headers = raw.iloc[5].astype(str).str.strip().str.upper()
    for col, prefix in [(10,'DMF'),(15,'EV-98'),(17,'EV-99'),(19,'EV-96'),(21,'EV-97'),(23,'MAX'),(39,'ACTIVATED')]:
        if not headers[col].startswith(prefix):
            raise ValueError(f'Unexpected S6 header at column {col+1}: {headers[col]}')
    d = raw.iloc[6:].copy()
    n = len(d)
    d = d[d[3].str.fullmatch('C[1-9][0-9]*',na=False) & d[1].notna()].copy()
    print('Source rows',n,'single-site rows',len(d))
    d['site_id'] = d[1].astype(str).str.strip()+':'+d[3].str[1:]
    d = d.drop_duplicates('site_id',keep=False)
    print('Unique unambiguous rows',len(d))
    if prior:
        ids = pd.read_csv(prior,usecols=['site_id']).site_id
        d = d[d.site_id.isin(ids)]
        print('Previously engaged subset',len(d))
    else:
        print('No development prior filter applied')
    out.mkdir(parents=True,exist_ok=True)
    x = d.loc[:,10:39].apply(pd.to_numeric,errors='coerce')
    x = x.where(x>0)
    meta = pd.DataFrame({'site_id':d.site_id,'excel_row':d.index+1})
    columns = {i:headers[i] for i in range(10,23)}
    pairs = [(a,a+2,'active_max',dose) for a,dose in [(19,5),(20,20),(15,5),(16,20)]]
    for i in [24,25,28,29,32,33,36,37]:
        condition = '_'.join(['TMT' if i<32 else 'isoTOP',
                              'soluble' if (i-24)%8<4 else 'particulate',
                              'activated' if i%2 else 'control'])
        columns[i],columns[i+2] = 'KB02_'+condition,'KB05_'+condition
        pairs.append((i,i+2,condition,500))
    pd.concat([meta,x[list(columns)].rename(columns=columns)],axis=1).to_csv(
        out/'S6_ratios.csv.gz',index=False)
    for name,block in [('active',x.loc[:,10:22]),('scout',x.loc[:,24:39])]:
        print(name,'measurements',block.count().sum(),'sites',block.notna().any(axis=1).sum())
    summaries, contrasts = [], []
    for i,j,condition,dose in pairs:
        a,b = x[i],x[j]
        left,right = (columns[k].split()[0].split('_')[0] for k in (i,j))
        for cutoff in ([4,5] if i>=24 else [4]):
            info = dict(left=left,right=right,condition=condition,dose_uM=dose,high=cutoff,low=1.2)
            win_a,win_b = (a>=cutoff)&(b<=1.2),(b>=cutoff)&(a<=1.2)
            summaries.append(dict(**info,measured_both=(a.notna()&b.notna()).sum(),
                                  left_wins=win_a.sum(),right_wins=win_b.sum()))
            contrasts.append(meta.assign(**info,R_left=a,R_right=b,
                winner=win_a.map({True:left,False:right})).loc[win_a|win_b])
    table = pd.DataFrame(summaries)
    results = pd.concat(contrasts,ignore_index=True)
    table.to_csv(out/'pair_counts.csv',index=False)
    results.to_csv(out/'discordant_pairs.csv',index=False)
    print(table.to_string(index=False))
    print(results.groupby(['left','right','high']).site_id.agg(['size','nunique']))

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--xlsx',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--prior',type=Path)
    args = p.parse_args()
    audit(args.xlsx,args.out or args.xlsx.parent/('S6_prior' if args.prior else 'S6_audit'),args.prior)

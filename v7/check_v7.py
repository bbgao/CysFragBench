"""Internal consistency checks for the aggregate results. Run without -O."""
import ast, hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
def read(n):
    return pd.read_csv(root/'Tables'/'Additional_files'/f'Additional file {n}.csv')
def equal(x,y):
    np.testing.assert_allclose(x,y,atol=1e-8,rtol=0)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__, 'Use Python without -O'
for i in range(38,49): assert (root/'Tables'/'Additional_files'/f'Additional file {i}.csv').stat().st_size>0
meta=root/'Run_metadata'
assert sha(root/'CysV7'/'folds.csv')==json.loads((meta/'settings.json').read_text())['registry']
prov=json.loads((meta/'provenance.json').read_text())
for f in range(5):
    order=prov[f'f{f}_panel.csv.json']['order']
    aligned=[r for k,r in prov.items() if k.startswith(f'f{f}_') and 'arm' in r]
    assert len(aligned)==17 and all(r['order']==order for r in aligned)
for task,reports in {'measured':(38,39,40),'shuffle':(41,42,43),'warhead':(44,),'series':(45,46),'threshold':(47,)}.items():
    orig=json.loads((meta/(task+'_original.json')).read_text())
    assert orig['folds']==list(range(5)) and orig['reps']==1000 and not orig['preview']
    for i in reports:
        assert sha(root/'Tables'/'Additional_files'/f'Additional file {i}.csv') in orig['files'].values()
m=read(38);coverage=read(39);fold=read(40);s=read(41);ret=read(42);w=read(44);z=read(48)
for d in [m,s,w,z]:
    equal(d.delta_pp,d.candidate_pct-d.baseline_pct)
    assert d.reps.eq(1000).all()
assert ret[ret.criterion!='window_same'].affected_groups.max()==0
assert ret.affected_groups.max()==3
assert len(z)==80 and not z.duplicated(['study','baseline','candidate']).any()
audit=(meta/'threshold_repair.txt').read_text()
assert json.loads((meta/'threshold_original.json').read_text())['files']['paired'] in audit
assert sha(root/'Tables'/'Additional_files'/'Additional file 48.csv') in audit
counts=read(47).set_index(['study','evaluation_CR'])
for study,part in z.groupby('study'):
    assert len(part)==20
    rates={}
    for key,cut in zip('ABCD',[4,2,4,2]):
        u=part[(part.baseline==key+'_D') & (part.candidate==key+'_DWE')].iloc[0]
        v=counts.loc[(study,cut)]
        assert part.groups.eq(v.groups).all() and part.candidates.eq(v.candidates).all()
        assert max(u.baseline_pct,u.candidate_pct)<=100*v.hit_groups/v.groups
        for suffix,val in [('D',u.baseline_pct),('DWE',u.candidate_pct),('gain',u.delta_pp)]:
            rates[key+'_'+suffix]=val
    for arm in ['D','DWE']:
        assert rates['A_'+arm]<=rates['B_'+arm] and rates['C_'+arm]<=rates['D_'+arm]
    rates.update(fit_effect_CR4=rates['C_gain']-rates['A_gain'],
                 fit_effect_CR2=rates['D_gain']-rates['B_gain'],
                 random=counts.loc[(study,4),'random_pct'],random_CR2=counts.loc[(study,2),'random_pct'])
    for record in part.itertuples():
        equal(rates[record.baseline],record.baseline_pct)
        equal(rates[record.candidate],record.candidate_pct)
    if study=='ALL':
        equal(rates['C_gain'],0.05889985317717805)
        equal(rates['fit_effect_CR4'],-0.29777147995128667)
for r in m.query("baseline=='D' and candidate=='DWE'").itertuples():
    panel,study=r.panel,r.study
    h=fold[(fold.study==study)&(fold.panel==panel)]
    assert len(h)==5 and h.groups.sum()==r.groups
    equal(h.net_successes.sum()*100/r.groups,r.delta_pp)
    q=s[(s.study==study)&(s.panel==panel)&s.candidate.eq('DWE')]
    u=q[(q.subset=='all')&q.baseline.str.startswith('S_')]
    assert len(u)==10
    for part in ['all','changed_every_seed']:
        a=q[(q.subset==part)&(q.baseline=='shuffle_mean')].iloc[0]
        assert a.groups==r.groups
        equal(u.delta_pp.mean(),a.delta_pp)
    ref=coverage[(coverage.panel==panel)&(coverage.study==study)].iloc[0]
    assert ref.groups==r.groups and ref.candidates==r.candidates
    assert max(r.candidate_pct,r.baseline_pct)<=100*ref.hit_groups/r.groups
    if panel=='III':
        c=z[z.study==study].set_index(['baseline','candidate'])
        a=c.loc['A_D','A_DWE']
        for k in ['groups','candidates','delta_pp','low_pp','high_pp']:
            equal(a[k],getattr(r,k))
        for k in ['D','DWE']:
            assert c.loc['A_'+k,'B_'+k].delta_pp>=0
        equal(c.loc['B_gain','D_gain'].delta_pp,c.loc['B_DWE','D_DWE'].delta_pp-c.loc['B_D','D_D'].delta_pp)
assert list(read(47).query("study=='ALL'").hit_groups)==[6763,27053]
assert w.query("warhead=='acrylamide_family' and study=='Gygi2024'").empty
assert len(read(46).query("removed==5 and study=='ALL'"))==2
grid=pd.read_csv(root.parent/'results/v5/grid12.csv')
sim=pd.read_csv(root.parent/'results/v5/similarity.csv')
plot=ast.parse((root/'Figures/plot_scaffold_sensitivity.py').read_text())
rows=next(ast.literal_eval(r.value) for r in plot.body if isinstance(r,ast.Assign) and getattr(r.targets[0],'id','')=='data')
for seed,vals,n,cut6,cut5 in rows:
    g=grid[grid.split_seed==seed].sort_values('model_seed')
    equal(g.delta_pp,vals)
    assert g.groups.eq(n).all()
    for cutoff,line in [('0.6',cut6),('0.5',cut5)]:
        name='reference' if seed==314 else f'split_{seed}'
        r=sim.query("study=='ALL' and fold=='ALL' and panel=='I' and baseline=='D' and candidate=='DWE' and run==@name and exclude_ge==@cutoff").iloc[0]
        equal([r.groups,r.unfiltered_same_groups_delta_pp,r.delta_pp,r.low_pp,r.high_pp],line)
assert len(pd.read_csv(root/'Table_1_source.csv'))==8
assert len(pd.read_csv(root/'Table_2_source.csv'))==24
print('Aggregate checks passed for both panels, five folds, ten reassignments, chemical sensitivity and all four training/evaluation combinations.')

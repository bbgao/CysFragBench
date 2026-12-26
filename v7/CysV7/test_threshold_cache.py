"""Verify the reporting path on five synthetic folds by exhaustive tie enumeration."""
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import repair_threshold_v7 as r
import report7


def test_threshold_cache():
    rng=np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);a=root/'cache';a.mkdir()
        for f in range(5):
            num=26
            t=pd.DataFrame({'site_id':np.repeat(['A:1','B:1','C:2','D:3'],num),'fold':f,'chem_row':np.tile(range(num),4),'study_id':['one']*2*num+['two']*2*num,'condition_id':'c','prior':1})
            t['protein']=t.site_id.str[0]
            t['y']=rng.binomial(1,.06,len(t));t['hit2']=np.maximum(t.y,rng.binomial(1,.16,len(t)))
            t['strict']=t.y.eq(t.hit2)
            g=a/f'f{f}_panel.csv.gz';t.to_csv(g,index=False)
            g.with_suffix('.json').write_text(json.dumps(dict(order=str(f),sha=r.sha(g))))
            for arm in r.arms:
                pp=a/f'f{f}_{arm}.npz';np.savez(pp,score=rng.integers(0,3,len(t))/2.)
                pp.with_suffix('.json').write_text(json.dumps(dict(order=str(f),sha=r.sha(pp),fold=f,arm=arm)))
        x=r.select(pd.concat([r.read_fold(root,f) for f in range(5)],ignore_index=True))
        g,rows=report7.threshold(x,r.arms,100)
        for i,(_,z) in enumerate(x.groupby(r.keys,sort=False,observed=True)):
            for letter,src,lab in [('A','','y'),('B','','hit2'),('C','B_','y'),('D','B_','hit2')]:
                for suffix in ['D','DWE']:
                    b=z[src+suffix].to_numpy()
                    cut=sorted(b)[-5]
                    y=z[lab].to_numpy()
                    expected=1.0 if any(y[b>cut]) else np.mean([any(y[list(idx)])for idx in itertools.combinations(np.flatnonzero(b==cut),5-sum(b>cut))])
                    assert abs(expected-g.loc[i,letter+'_'+suffix])<1e-12
        print('All 160 group-by-model-by-threshold results agree with enumeration of possible tied choices.')
        assert (g.B_DWE != g.C_DWE).any()


if __name__ == "__main__":
    test_threshold_cache()

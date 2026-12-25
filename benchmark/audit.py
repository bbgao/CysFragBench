"""Paired study summaries for the five-fragment benchmark."""
from pathlib import Path
import pandas as pd
import numpy as np
from tanimoto import log, check, sha, top
HERE = Path(__file__).resolve().parent
AFHASH = "4800ac0b33b6791863bb811589577ceaf53116de4490a102d900ffaefacd5054"


def success(y, s):
    return top(y, s, None)[0] if y.any() else 0.0


def paired(frame, arms, seed=314, reps=1000):
    """Clustered protein bootstrap. One draw includes all conditions and folds for a protein."""
    if frame.empty:
        return []
    g = frame.groupby("protein", observed=True, sort=True)
    v = g[arms].sum().to_numpy(float)
    n = g.size().to_numpy()
    rng = np.random.default_rng(seed)

    def draw():
        ix = rng.integers(0, len(n), len(n))
        return 100 * v[ix].sum(axis=0) / n[ix].sum()

    res = np.array([draw() for _ in range(reps)])
    means = 100 * v.sum(axis=0) / n.sum()
    rows = []
    for j in range(1, len(arms)):
        lo, hi = np.quantile(res[:, j] - res[:, 0], [0.025, 0.975])
        rows.append(
            dict(
                groups=len(frame),
                sites=frame.site_id.nunique(),
                proteins=len(n),
                hit_groups=int((frame.hits > 0).sum()),
                baseline=arms[0],
                candidate=arms[j],
                baseline_pct=means[0],
                candidate_pct=means[j],
                delta_pp=means[j] - means[0],
                low_pp=lo,
                high_pp=hi,
            )
        )
    return rows


def strata(t):
    yield "ALL", t
    yield from t.groupby("study_id", observed=True)


def ranking_report(t, arms):
    return pd.DataFrame(
        [dict(study=s, **r) for s, g in strata(t) for r in paired(g, arms)]
    )

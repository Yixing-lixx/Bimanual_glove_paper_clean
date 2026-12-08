"""S10: statistics (method section 5.7; decisions CT13-1, CT13-2, CT12-2a, CT12-2b).

Phase comparisons: per tempo, 4 comparisons (Staged-T and Staged-rel vs Direct, within Linear and within GMR).
Per unit the paired difference (Staged - Direct); unit differences averaged within each participant.
R2 is the only tested metric (CT13-2): two-sided Wilcoxon signed-rank test over the 10 participant means (exact
distribution); Holm correction within each tempo (one family of 4 tests). Reported: median unit difference, median
participant difference, participants and units improved, rank-biserial correlation of the participant means
(r = (W+ - W-) / (W+ + W-), signed so that positive = Staged better).
RMSE is descriptive only (CT13-2): the same medians and improved counts (RMSE down = improved); W, p, p_holm and
rank_biserial are left empty. Direct-GB and Direct-LSTM are only described (medians), not tested.
Segmentation (CT12-2a, CT12-2b): rel vs T for the online tracking rate only (eta2 dropped in T12.a), the same
procedure, a separate family of 1 test (Holm p = p); kept in the repository only.

Input:  <BG_OUT>/s7/units.csv, <BG_OUT>/s9/segmentation/units.csv
Output: results/table5_stats.csv   phase comparisons (metric x tempo x comparison)
        results/seg_stats.csv      rel vs T

Run:  python scripts/s10_stats.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from bgclean import evaluation as EV  # noqa: E402

COMPARISONS = [('Staged-T-Linear', 'Direct-Linear'), ('Staged-rel-Linear', 'Direct-Linear'),
               ('Staged-T-GMR', 'Direct-GMR'), ('Staged-rel-GMR', 'Direct-GMR')]
METRICS = {'R2': 1, 'RMSE': -1}                 # +1: higher is better
TESTED = ('R2',)                                # CT13-2: RMSE is descriptive only


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p values (step-down, monotone, capped at 1)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def rank_biserial(d: np.ndarray) -> float:
    """(W+ - W-) / (W+ + W-) over the non-zero differences (average ranks of |d|)."""
    from scipy.stats import rankdata
    d = d[d != 0]
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_test(unit_diff: pd.Series, participant: pd.Series, sign: int, test: bool = True) -> dict:
    """unit_diff = a - b per unit; sign +1 if larger is better. Wilcoxon on participant means of sign * diff;
    test=False gives only the descriptive part (W, p, rank_biserial NaN)."""
    from scipy.stats import wilcoxon
    g = (sign * unit_diff).groupby(participant).mean()
    out = {'n_participants': len(g), 'n_units': len(unit_diff),
           'median_unit_diff': float(unit_diff.median()), 'median_participant_diff': float((sign * g).median()),
           'participants_improved': int((g > 0).sum()), 'units_improved': int((sign * unit_diff > 0).sum()),
           'W': np.nan, 'p': np.nan, 'rank_biserial': np.nan}
    if test:
        res = wilcoxon(g.values, alternative='two-sided', method='exact')
        out.update(W=float(res.statistic), p=float(res.pvalue), rank_biserial=rank_biserial(g.values))
    return out


def phase_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, sign in METRICS.items():
        for w in EV.TEMPOS:
            wide = df[df.tempo == w].pivot_table(index=['unit', 'participant'], columns='model', values=metric)
            fam = []
            for a, b in COMPARISONS:
                d = (wide[a] - wide[b]).reset_index()
                fam.append({'metric': metric, 'tempo': w, 'comparison': f'{a} vs {b}',
                            'median_a': float(wide[a].median()), 'median_b': float(wide[b].median()),
                            **paired_test(d[0], d.participant, sign, metric in TESTED)})
            adj = holm([r['p'] for r in fam]) if metric in TESTED else [np.nan] * len(fam)
            for r, pa in zip(fam, adj):
                r['p_holm'] = pa
            rows += fam
    return pd.DataFrame(rows)


def seg_tests(seg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, a, b in (('tracking', 'track_rel', 'track_T'),):
        d = (seg[a] - seg[b]).reset_index(drop=True)
        rows.append({'quantity': name, 'comparison': 'rel vs T', 'median_rel': float(seg[a].median()),
                     'median_T': float(seg[b].median()),
                     **paired_test(d, seg.participant.reset_index(drop=True), 1)})
    for r, pa in zip(rows, holm([r['p'] for r in rows])):
        r['p_holm'] = pa
    return pd.DataFrame(rows)


def main():
    argparse.ArgumentParser(description=__doc__.split('\n')[0]).parse_args()
    df = pd.read_csv(C.out_root() / 's7' / 'units.csv')
    res = C.REPO / 'results'
    res.mkdir(exist_ok=True)
    ph = phase_tests(df)
    ph.round(6).to_csv(res / 'table5_stats.csv', index=False)
    seg = pd.read_csv(C.out_root() / 's9' / 'segmentation' / 'units.csv')
    st = seg_tests(seg)
    st.round(6).to_csv(res / 'seg_stats.csv', index=False)
    pd.set_option('display.width', 250)
    print(ph[['metric', 'tempo', 'comparison', 'median_unit_diff', 'participants_improved', 'units_improved', 'p',
              'p_holm', 'rank_biserial']].round(4).to_string(index=False))
    print(st.round(4).to_string(index=False))


if __name__ == '__main__':
    main()

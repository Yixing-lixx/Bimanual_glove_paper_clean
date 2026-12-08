"""S2: trial selection and units (method section 1.1, decisions CT4-1a, CT4-1b, CT4-2).

Per group (participant x task):
  1. drop recordings shorter than half the group's median length (median over all recordings of the group);
  2. if more than MAX_TRIALS remain, keep the MAX_TRIALS with the highest share of frames in which both hands are
     detected (S1 after CT3-1), ties broken by the lower recording index.
Each group gives two units, one per choice of the contralateral hand c: `<p>_<task>_cL` (c = anatomical left hand,
slot 0) and `<p>_<task>_cR` (c = right hand, slot 1). Both units of a group use the same trials.
"""

from __future__ import annotations

import pandas as pd

MAX_TRIALS = 15
SHORT_FRACTION = 0.5
HANDS = {'L': 0, 'R': 1}         # anatomical hand -> landmark slot (CT2-1b)


def select_trials(summary: pd.DataFrame, max_trials: int = MAX_TRIALS,
                  short_fraction: float = SHORT_FRACTION) -> pd.DataFrame:
    """summary: out/s1/summary.csv (trial_id, n_frames, det_rate_left / right / both). Returns one row per
    recording with participant, task, index, duration, detection rates, `kept` and `reason`."""
    d = summary[['trial_id', 'n_frames', 'det_rate_left', 'det_rate_right', 'det_rate_both']].copy()
    parts = d.trial_id.str.split('_', expand=True)
    d.insert(1, 'participant', parts[0])
    d.insert(2, 'task', parts[1])
    d.insert(3, 'index', parts[2].astype(int))
    d['duration_s'] = d.n_frames / 30.0
    d['group_median_frames'] = d.groupby(['participant', 'task']).n_frames.transform('median')
    d['kept'] = True
    d['reason'] = ''
    short = d.n_frames < short_fraction * d.group_median_frames
    d.loc[short, ['kept', 'reason']] = [False, f'shorter than {short_fraction:g} x group median']
    for _, g in d[d.kept].groupby(['participant', 'task']):
        if len(g) > max_trials:
            order = g.sort_values(['det_rate_both', 'index'], ascending=[False, True])
            drop = order.index[max_trials:]
            d.loc[drop, ['kept', 'reason']] = [False, f'not in the {max_trials} with the highest both-hands rate']
    d['rank_both_in_group'] = d[d.kept | (d.reason != '') & ~short].groupby(['participant', 'task']) \
        .det_rate_both.rank(ascending=False, method='first')
    return d


def make_units(trials: pd.DataFrame) -> pd.DataFrame:
    """Two units per group from the kept trials."""
    rows = []
    for (p, task), g in trials[trials.kept].groupby(['participant', 'task'], sort=False):
        ids = g.sort_values('index').trial_id.tolist()
        for c in ('L', 'R'):
            a = 'R' if c == 'L' else 'L'
            rows.append({'unit': f'{p}_{task}_c{c}', 'participant': p, 'task': task, 'c_hand': c, 'a_hand': a,
                         'c_slot': HANDS[c], 'a_slot': HANDS[a], 'n_trials': len(ids), 'trials': ';'.join(ids)})
    return pd.DataFrame(rows)


def dataset_table(trials: pd.DataFrame) -> pd.DataFrame:
    """Table 1: per group the number of trials, duration median [range] and frame-pooled detection rates."""
    rows = []
    for (p, task), g in trials.groupby(['participant', 'task'], sort=False):
        k = g[g.kept]
        w = k.n_frames
        rows.append({'participant': p, 'task': task, 'n_recorded': len(g),
                     'n_short': int((g.reason.str.startswith('shorter')).sum()),
                     'n_capped': int((g.reason.str.startswith('not in')).sum()), 'n_trials': len(k),
                     'duration_median_s': round(k.duration_s.median(), 2),
                     'duration_min_s': round(k.duration_s.min(), 2), 'duration_max_s': round(k.duration_s.max(), 2),
                     'n_frames': int(w.sum()),
                     'det_rate_left': round(float((k.det_rate_left * w).sum() / w.sum()), 3),
                     'det_rate_right': round(float((k.det_rate_right * w).sum() / w.sum()), 3),
                     'det_rate_both': round(float((k.det_rate_both * w).sum() / w.sum()), 3)})
    return pd.DataFrame(rows)

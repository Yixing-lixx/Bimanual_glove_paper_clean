"""S2: select the trials of each group and define the 38 units (method section 1.1, decisions CT4-1a, CT4-1b, CT4-2).

Input:  <BG_OUT>/s1/summary.csv (S1 after CT3-1: frame counts and detection rates per recording)
Output: <BG_OUT>/s2/trials.csv          one row per recording: participant, task, index, n_frames, duration,
                                        detection rates, group median, kept, reason
        <BG_OUT>/s2/units.csv           one row per unit (<p>_<task>_cL / _cR): c / a hand and slot, trial list
        <BG_OUT>/s2/params.json         parameters
        p/tables/table1_dataset.csv     per group: recordings, excluded, trials, duration median [range],
                                        frame-pooled detection rate of each hand

Run:  python scripts/s2_trials.py
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from bgclean.trials import MAX_TRIALS, SHORT_FRACTION, dataset_table, make_units, select_trials  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--max-trials', type=int, default=MAX_TRIALS)
    ap.add_argument('--short-fraction', type=float, default=SHORT_FRACTION)
    ap.add_argument('--tables', type=Path, default=C.TABLES, help='folder of the paper tables (CT14-2)')
    args = ap.parse_args()

    s1 = C.out_root() / 's1' / 'summary.csv'
    out = C.step_dir('s2')
    trials = select_trials(pd.read_csv(s1), args.max_trials, args.short_fraction)
    units = make_units(trials)
    table = dataset_table(trials)
    trials.to_csv(out / 'trials.csv', index=False)
    units.to_csv(out / 'units.csv', index=False)
    args.tables.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.tables / 'table1_dataset.csv', index=False)
    json.dump({'input': str(s1), 'max_trials': args.max_trials, 'short_fraction': args.short_fraction,
               'rule': 'CT4-1b: drop recordings shorter than short_fraction x group median (median over all '
                       'recordings); if more than max_trials remain keep those with the highest det_rate_both, '
                       'ties to the lower index', 'units': 'CT4-2: <p>_<task>_cL / _cR, slot 0 = left, 1 = right'},
              open(out / 'params.json', 'w'), indent=2)

    k = trials[trials.kept]
    print(f'{len(trials)} recordings, {len(k)} kept, {k.n_frames.sum()} frames; {len(units)} units')
    print('trials per group:', table.n_trials.min(), '-', table.n_trials.max(), 'median', table.n_trials.median())
    print(f'duration {k.duration_s.min():.2f}-{k.duration_s.max():.2f} s')
    print(trials[~trials.kept][['trial_id', 'n_frames', 'det_rate_both', 'reason']].to_string(index=False))


if __name__ == '__main__':
    main()

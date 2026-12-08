"""S8: tempo perturbations of every trial of every unit, and their feature parts (method sections 5.1, 5.2, 5.6).

Per unit (its own random generator, seed crc32('<p>|<task>|c<L/R>') mod 2^31): for every trial, in the unit's trial
order, the source sequences of the four tempos; the raw pixels and detections are warped, the causal preprocessing
and the s-independent feature parts are redone (c = the unit's contralateral slot), the target y of the assisted
hand is warped, and the scoring mask is the warped detection of the assisted hand. Every trial is a test trial in
one fold of leave-one-trial-out, so this is computed once per unit and read by S7.

Input:  <BG_OUT>/s2/units.csv, <BG_OUT>/s3/<trial_id>.npz (pix, det, y, width), <BG_OUT>/s5 (original-tempo parts)
Output: <BG_OUT>/s8/<unit>.npz     keys t<i>_<tempo>_<part key> (features.PART_KEYS), t<i>_<tempo>_y,
                                   t<i>_<tempo>_mask, t<i>_<tempo>_src; trial_ids
        <BG_OUT>/s8/warps.csv      per unit, trial and tempo: length, local start a / pause frame p, scored frames
        <BG_OUT>/s8/params.json

Run:  python scripts/s8_tempo.py
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from bgclean import data as DA  # noqa: E402
from bgclean import evaluation as EV  # noqa: E402
from bgclean.features import PART_KEYS  # noqa: E402


def run_unit(row: dict) -> list[dict]:
    ids = DA.trial_ids(row)
    s3 = [DA.s3(t, ('pix', 'det', 'y', 'width')) for t in ids]
    maps = EV.unit_warp_maps(row['participant'], row['task'], row['c_hand'], [len(z['pix']) for z in s3])
    again = EV.unit_warp_maps(row['participant'], row['task'], row['c_hand'], [len(z['pix']) for z in s3])
    if not all(np.array_equal(a[w], b[w]) for a, b in zip(maps, again) for w in EV.TEMPOS):
        raise RuntimeError(f'{row["unit"]}: warps not reproducible')
    store, rows = {'trial_ids': np.array(ids)}, []
    for i, (tid, z, mp) in enumerate(zip(ids, s3, maps)):
        T = len(z['pix'])
        vers = EV.tempo_versions(z['pix'], z['det'], z['y'][:, row['a_slot']], row['c_slot'], int(z['width']), mp,
                                 parts_none=DA.parts(tid, row['c_slot']))
        for w, v in vers.items():
            for k in PART_KEYS:
                store[f't{i}_{w}_{k}'] = v['parts'][k]
            store[f't{i}_{w}_y'], store[f't{i}_{w}_mask'], store[f't{i}_{w}_src'] = v['y'], v['mask'], v['src']
            src = v['src']
            extra = {}
            if w == 'local':
                extra['local_start'] = int(np.flatnonzero(np.diff(src) < 1 - 1e-9)[0])
            if w == 'pause':
                extra['pause_frame'] = int(src[np.flatnonzero(np.diff(src) == 0)[0]])
            rows.append({'unit': row['unit'], 'trial_id': tid, 'tempo': w, 'T': T, 'length': len(src),
                         'n_scored': int(v['mask'].sum()), **extra})
    np.savez_compressed(C.step_dir('s8') / f'{row["unit"]}.npz', **store)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    units = DA.units()
    out = C.step_dir('s8')
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for rs in ex.map(run_unit, units.to_dict('records')) for r in rs]
    w = pd.DataFrame(rows)
    w.to_csv(out / 'warps.csv', index=False)
    json.dump({'tempos': list(EV.TEMPOS), 'global_factor': 1.5, 'local_window': 'floor(0.25 T)', 'local_factor': 2.5,
               'local_start': 'uniform in {floor(0.15 T), ..., floor(0.85 T) - w - 1}',
               'pause_frames': EV.PAUSE_FRAMES, 'pause_frame': 'uniform in {floor(0.3 T), ..., floor(0.7 T) - 1}',
               'seed': "crc32('<p>|<task>|c<L/R>') mod 2^31, one generator per unit, trial order, then global, "
                       "local, pause", 'mask': 'warped detection of the assisted hand > 1 - 1e-9'},
              open(out / 'params.json', 'w'), indent=2)
    piv = w.pivot_table(index=['unit', 'trial_id', 'T'], columns='tempo', values='length').reset_index()
    T = piv['T']
    ok = {'none': (piv['none'] == T).all(), 'global': (piv['global'] == (T * 1.5).round()).all(),
          'local': (piv['local'] == T - (0.25 * T).astype(int) + (2.5 * (0.25 * T).astype(int)).round()).all(),
          'pause': (piv['pause'] == T + 21).all()}
    print(len(units), 'units,', len(piv), 'unit-trials; lengths as in 5.6:', ok)
    print(w.groupby('tempo')[['length', 'n_scored']].sum())


if __name__ == '__main__':
    main()

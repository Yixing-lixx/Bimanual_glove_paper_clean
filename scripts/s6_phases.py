"""S6: choose k_rel once per unit on all its trials, and draw offline labels and online posteriors of example
units (method sections 4.2-4.4, decisions CT7-1, CT6-2).

For k: s, f_rel pruning and robust z + PCA 8 are fitted once on all trials of the unit (as in 4.3); K = 2..6,
5 random trial folds (seed 0), held-out NLL per frame, Kneedle. The chosen k is used in every fold (S7).
Examples: one trial left out, phases fitted on the other trials, rel / T offline labels of the left-out trial and
the online posteriors of both gates.

Input:  <BG_OUT>/s2/units.csv, <BG_OUT>/s5/<trial_id>.npz, <BG_OUT>/s3/<trial_id>.npz (y, for the figure)
Output: <BG_OUT>/s6/k.csv              per unit: k_rel, NLL per frame (mean, SE) for K = 2..6
        <BG_OUT>/s6/examples.png       offline labels and online posteriors of 3 units
        <BG_OUT>/s6/params.json

Run:  python scripts/s6_phases.py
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
from bgclean import phases as PH  # noqa: E402
from bgclean.features import StateTransform  # noqa: E402


def unit_z(row: dict) -> list[np.ndarray]:
    parts = [DA.parts(t, row['c_slot']) for t in DA.trial_ids(row)]
    st = StateTransform().fit(parts)
    return [st.transform(p)['z_rel'] for p in parts]


def choose(row: dict) -> dict:
    sel = PH.select_k(PH.add_time(unit_z(row)))
    out = {'unit': row['unit'], 'n_trials': row['n_trials'], 'k_rel': sel['k']}
    for K, (m, se) in sel['curve'].items():
        out[f'nll_K{K}'], out[f'se_K{K}'] = m, se
    return out


def example(ax_rows, row: dict, k: int, test: int):
    ids = DA.trial_ids(row)
    parts = [DA.parts(t, row['c_slot']) for t in ids]
    tr = [j for j in range(len(ids)) if j != test]
    st = StateTransform().fit([parts[j] for j in tr])
    Z = [st.transform(parts[j])['z_rel'] for j in tr]
    ph = PH.Phases().fit(Z, k)
    z = st.transform(parts[test])['z_rel']
    off, gam = ph.offline_labels(z), ph.gamma(z)
    y = DA.s3(ids[test], ('y',))['y'][:, row['a_slot']]
    t = np.arange(len(z)) / 30.0
    cmap = __import__('matplotlib').colormaps['viridis']
    for ax, p in zip(ax_rows, ('rel', 'T')):
        for j in range(k):
            ax.fill_between(t, 0, gam[p][:, j], where=None, step='mid', alpha=0.0)
        bottom = np.zeros(len(t))
        for j in range(k):
            ax.fill_between(t, bottom, bottom + gam[p][:, j], color=cmap(j / max(k - 1, 1)), alpha=0.75, lw=0)
            bottom += gam[p][:, j]
        for j in range(k):
            sel = off[p] == j
            ax.fill_between(t, 1.02, 1.12, where=sel, color=cmap(j / max(k - 1, 1)), lw=0, step='mid')
        ax2 = ax.twinx()
        ax2.plot(t, y, color='k', lw=1)
        ax2.set_yticks([])
        acc = float((gam[p].argmax(1) == off[p]).mean())
        ax.set_ylim(0, 1.14)
        ax.set_ylabel(f'{p}\nγ', rotation=0, ha='right', va='center')
        ax.set_title(f'{row["unit"]}  {ids[test]}  k = {k}  {p}: band = offline, area = online γ, line = y;'
                     f' argmax γ = offline in {acc:.0%} of frames', fontsize=8, loc='left')
    ax_rows[-1].set_xlabel('time (s)')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--examples', nargs='*', default=['p3_bp_cR', 'p6_cs_cL', 'p9_bp_cL'])
    args = ap.parse_args()
    units = DA.units()
    out = C.step_dir('s6')
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(choose, units.to_dict('records')))
    k = pd.DataFrame(rows)
    k.to_csv(out / 'k.csv', index=False)
    json.dump({'k_range': list(PH.K_RANGE), 'n_folds': PH.N_FOLDS, 'seed': PH.SEED, 'var_floor': PH.VAR_FLOOR,
               'min_run': PH.MIN_RUN, 'max_iter': 20, 'criterion': 'held-out NLL per frame, Kneedle',
               'features': 'z_rel (s, pruning, robust z + PCA 8 fitted on all trials of the unit) + phi'},
              open(out / 'params.json', 'w'), indent=2)
    print(k[['unit', 'n_trials', 'k_rel'] + [f'nll_K{K}' for K in PH.K_RANGE]].round(3).to_string(index=False))
    print('k_rel distribution:', k.k_rel.value_counts().sort_index().to_dict())

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2 * len(args.examples), 1, figsize=(10, 2.0 * 2 * len(args.examples)))
    for i, name in enumerate(args.examples):
        row = units[units.unit == name].iloc[0].to_dict()
        example(axes[2 * i:2 * i + 2], row, int(k[k.unit == name].k_rel.iloc[0]), test=0)
    fig.tight_layout()
    fig.savefig(out / 'examples.png', dpi=120)
    print('->', out / 'examples.png')


if __name__ == '__main__':
    main()

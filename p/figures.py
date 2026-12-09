"""S11: paper figures A-F (tasks.md T14, T14.a) and online figure O1 (PO2) as pdf and png, each with its data as
csv, in p/figures/.

    A  target: (a, b) y of a typical unit, all trials over linearly normalised time and on the DBA template axis;
       (c-e) the 5 candidate targets over the 38 units: consistency, roughness, noise ceiling (CT11-1d, CT11-2)
    B  segmentation example: rel and T labels of every trial of the typical unit, with y
    C  rel vs T over the 38 units: AMI(rel, T) per unit and online tracking rate (paired); no eta2 (CT12-2b)
    D  main result: original-tempo R2 of the 8 models (unit points and box)
    E  tempo robustness: median R2 and interquartile range of each model under the 4 tempos
    F  example prediction: one held-out trial of the typical unit, y and the Linear models' predictions with the
       Direct-LSTM and the phase posteriors; original tempo and pause
    O1 glove characterisation (PO2, CPO2-2): (a) cycles 2-4 of the example sine test of each amplitude, command and
       measured pressure; (b) the cycle profile, mean and range of the measured pressure over all used cycles
Typical unit: the unit whose original-tempo Direct-Linear R2 is closest to the median over the 38 units; example
trial (F): the unit's trial with the median per-trial Staged-T-Linear R2. Palette, fonts and sizes: p/style.py.
Tasks, units and trials are shown as BP / BO, 'P3-BP-cL', 'P3-BP-01' (CT14-3, p/style.py); the data csv keep the
internal ids (bp / cs, 'p3_bp_cL') and add the display name as label / unit_label / task_label.
Presentation only (CT14-2): every value is read from the analysis outputs below.

Input:  <BG_OUT>/s7/units.csv, pred/, <BG_OUT>/s8/<unit>.npz, <BG_OUT>/s9/targets/aligned/, <BG_OUT>/s9/segmentation/;
        O1: <BG_OUT>/po2/traces.csv, profile.csv (scripts/po2_glove_char.py)
Output: p/figures/fig{A..F}_*.pdf / .png / _data.csv, p/figures/params.json; p/figures/figO1_glove_sine.*

Run:  python p/figures.py            (every figure; O1 when scripts/po2_glove_char.py has run)
      python p/figures.py O1         (only figure O1)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from bgclean import evaluation as EV  # noqa: E402
from p.style import (AXIS, BASE, CAND_LABEL, CAND_ORDER, GRID, INK, INK2, MODELS, RAMP, STRUCT,  # noqa: E402,F401
                     TEMPO_LABEL, W1, W2, color_of, style, task_label, trial_label, unit_label)

FIG = C.FIGURES


def labelled(d: pd.DataFrame) -> pd.DataFrame:
    """The data with the display names (CT14-3) appended as unit_label and task_label; the internal keys stay."""
    return d.assign(unit_label=d.unit.map(unit_label), task_label=d.task.map(task_label))


def save(fig, name: str, data: pd.DataFrame):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight')
    data.to_csv(FIG / f'{name}_data.csv', index=False)
    plt.close(fig)


def typical_unit(units: pd.DataFrame) -> str:
    d = units[(units.model == 'Direct-Linear') & (units.tempo == 'none')].set_index('unit').R2
    return str((d - d.median()).abs().idxmin())


def s8_y(unit: str) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    with np.load(C.out_root() / 's8' / f'{unit}.npz') as z:
        ids = [str(t) for t in z['trial_ids']]
        return ids, [z[f't{i}_none_y'] for i in range(len(ids))], [z[f't{i}_none_mask'] for i in range(len(ids))]


def fig_a(unit: str):
    ids, ys, ms = s8_y(unit)
    with np.load(C.out_root() / 's9' / 'targets' / 'aligned' / f'{unit}.npz') as z:
        al = z['aligned'][:, :, list(z['candidates']).index('thumb_fingers')].astype(float)
    yall = np.concatenate([y[m] for y, m in zip(ys, ms)])
    al = al * (yall.std() + 1e-12) + yall.mean()
    fig = plt.figure(figsize=(W2, 4.6))
    gs = fig.add_gridspec(2, 6, height_ratios=(1.0, 1.0), hspace=0.75, wspace=0.9)
    ax = [fig.add_subplot(gs[0, :3])]
    ax.append(fig.add_subplot(gs[0, 3:], sharey=ax[0]))
    rows = []
    for tid, y, m in zip(ids, ys, ms):
        t = np.arange(len(y)) / (len(y) - 1)
        yy = np.where(m, y, np.nan)
        ax[0].plot(t, yy, color=STRUCT['Direct'], lw=0.8, alpha=0.55)
        rows += [{'panel': 'normalised_time', 'trial_id': tid, 'label': trial_label(tid), 'x': a, 'y': b}
                 for a, b in zip(t, yy)]
    M = al.shape[1]
    tm = np.arange(M) / (M - 1)
    for tid, a in zip(ids, al):
        ax[1].plot(tm, a, color=STRUCT['Direct'], lw=0.8, alpha=0.55)
        rows += [{'panel': 'dba_aligned', 'trial_id': tid, 'label': trial_label(tid), 'x': x, 'y': v}
                 for x, v in zip(tm, a)]
    tmpl = np.nanmean(al, axis=0)
    ax[1].plot(tm, tmpl, color=INK, lw=2.0, label='cross-trial mean')
    rows += [{'panel': 'dba_aligned', 'trial_id': 'mean', 'label': 'mean', 'x': x, 'y': v} for x, v in zip(tm, tmpl)]
    ax[0].set(xlabel='normalised time', ylabel='y (palm lengths)',
              title=f'(a) {unit_label(unit)}: {len(ids)} trials, linear time')
    ax[1].set(xlabel='DBA template axis (normalised)', title='(b) aligned on bimanual relation (DBA)')
    ax[1].legend(loc='upper right')
    # (c-e) candidates over the 38 units: y highlighted, the others in neutral grey; bar = median
    cand = pd.read_csv(C.out_root() / 's9' / 'targets' / 'units.csv')
    for j, (col, title) in enumerate((('consistency', '(c) consistency C'), ('roughness', '(d) roughness'),
                                      ('R2_ceiling', '(e) noise ceiling R²max'))):
        a = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        for i, c in enumerate(CAND_ORDER):
            v = cand.loc[cand.candidate == c, col].to_numpy()
            x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(v))
            a.scatter(x, v, s=6, color=STRUCT['Direct'] if c == 'thumb_fingers' else INK2,
                      alpha=0.8 if c == 'thumb_fingers' else 0.45, linewidth=0, zorder=2)
            a.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=INK, lw=1.6, zorder=3)
            rows += [{'panel': col, 'trial_id': u, 'label': unit_label(u), 'x': c, 'y': w}
                     for u, w in zip(cand.loc[cand.candidate == c, 'unit'], v)]
        a.set_xticks(range(len(CAND_ORDER)), [CAND_LABEL[c] for c in CAND_ORDER], rotation=60, ha='right')
        a.set_title(title)
    save(fig, 'figA_target', pd.DataFrame(rows))


def bands(ax, lab: np.ndarray, y0: float, h: float, k: int):
    """Colour band of a label sequence over normalised time between y0 and y0 + h."""
    T = len(lab)
    edges = np.r_[0, np.flatnonzero(np.diff(lab)) + 1, T]
    for a, b in zip(edges[:-1], edges[1:]):
        ax.add_patch(plt.Rectangle((a / T, y0), (b - a) / T, h, color=RAMP[int(np.round(lab[a] * 4 / max(k - 1, 1)))],
                                   lw=0))


def fig_b(unit: str):
    with np.load(C.out_root() / 's9' / 'segmentation' / 'labels' / f'{unit}.npz') as z:
        ids, k = [str(t) for t in z['trial_ids']], int(z['k'])
        lab = {t: (z[f'{t}_rel'], z[f'{t}_T'], z[f'{t}_y'], z[f'{t}_mask']) for t in ids}
    yall = np.concatenate([v[2][v[3]] for v in lab.values()])
    lo, hi = np.percentile(yall, [1, 99])
    fig, ax = plt.subplots(figsize=(W2, 0.32 * len(ids) + 0.7))
    rows = []
    for r, tid in enumerate(ids):
        rel, T, y, m = lab[tid]
        y0 = len(ids) - 1 - r
        bands(ax, rel, y0 + 0.49, 0.41, k)
        bands(ax, T, y0 + 0.04, 0.41, k)
        t = (np.arange(len(y)) + 0.5) / len(y)
        ys = y0 + 0.04 + 0.86 * np.clip((y - lo) / (hi - lo), 0, 1)
        ax.plot(t, np.where(m, ys, np.nan), color='white', lw=0.9,
                path_effects=[pe.Stroke(linewidth=2.2, foreground=INK), pe.Normal()])
        rows += [{'trial_id': tid, 'label': trial_label(tid), 't_norm': a, 'rel': int(b), 'T': int(c), 'y': float(d),
                  'scored': bool(e)}
                 for a, b, c, d, e in zip(t, rel, T, y, m)]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(ids))
    ax.set_yticks(np.arange(len(ids)) + 0.5, [t.split('_')[-1] for t in ids[::-1]])
    ax.grid(False)
    ax.set(xlabel='normalised time', ylabel='trial')
    ax.set_title(f'{unit_label(unit)}, k = {k}: upper band rel (bimanual segmentation), lower band T (equal time); '
                 'line = y',
                 loc='left')
    handles = [plt.Rectangle((0, 0), 1, 1, color=RAMP[int(np.round(j * 4 / max(k - 1, 1)))]) for j in range(k)]
    ax.legend(handles, [f'phase {j + 1}' for j in range(k)], ncol=k, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    save(fig, 'figB_segmentation', pd.DataFrame(rows))


def fig_c():
    seg = pd.read_csv(C.out_root() / 's9' / 'segmentation' / 'units.csv')
    fig, ax = plt.subplots(1, 2, figsize=(W1 * 1.25, 2.3))
    a = ax[0]                                   # AMI(rel, T): one value per unit, deterministic jitter
    jit = np.random.default_rng(0).uniform(-0.15, 0.15, len(seg))
    a.scatter(jit, seg.AMI_rel_T, s=14, color=STRUCT['Staged-rel'], edgecolor='white', linewidth=0.6, zorder=2)
    a.plot([-0.25, 0.25], [seg.AMI_rel_T.median()] * 2, color=INK, lw=2.0, zorder=3)
    a.annotate(f'{seg.AMI_rel_T.median():.2f}', (0.28, seg.AMI_rel_T.median()), va='center', fontsize=7, color=INK)
    a.set_xticks([])
    a.set_xlim(-0.5, 0.75)
    a.set_ylim(0, 1)
    a.set_title(f'AMI(rel, T) per unit\n{len(seg)} units')
    for a, (q, title) in zip(ax[1:], ((('track_T', 'track_rel'), 'online tracking rate'),)):
        for _, r in seg.iterrows():
            a.plot([0, 1], [r[q[0]], r[q[1]]], color=AXIS, lw=0.6, zorder=1)
        for x, col, c in ((0, q[0], STRUCT['Staged-T']), (1, q[1], STRUCT['Staged-rel'])):
            a.scatter(np.full(len(seg), x), seg[col], s=14, color=c, edgecolor='white', linewidth=0.6, zorder=2)
            a.plot([x - 0.18, x + 0.18], [seg[col].median()] * 2, color=INK, lw=2.0, zorder=3)
            a.annotate(f'{seg[col].median():.2f}', (x + 0.2, seg[col].median()), va='center', fontsize=7,
                       color=INK)
        better = int((seg[q[1]] > seg[q[0]]).sum())
        a.set_xticks([0, 1], ['T', 'rel'])
        a.set_xlim(-0.4, 1.55)
        a.set_title(f'{title}\nrel > T in {better}/{len(seg)} units')
    save(fig, 'figC_segmentation_compare', labelled(seg[['unit', 'participant', 'task', 'c_hand', 'k', 'AMI_rel_T',
                                                          'track_rel', 'track_T']]))


def fig_d(units: pd.DataFrame):
    d = units[units.tempo == 'none']
    pos = [0, 1, 2, 3.6, 4.6, 5.6, 7.2, 8.2]
    fig, ax = plt.subplots(figsize=(W2, 2.6))
    rng = np.random.default_rng(0)
    for x, m in zip(pos, MODELS):
        v = d[d.model == m].R2.values
        if not len(v):
            continue
        ax.boxplot(v, positions=[x], widths=0.5, showfliers=False, medianprops={'color': INK, 'lw': 1.5},
                   boxprops={'color': AXIS}, whiskerprops={'color': AXIS}, capprops={'color': AXIS})
        mk = BASE[m][1] if m in BASE else 'o'
        ax.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, s=10, marker=mk, color=color_of(m), edgecolor='white',
                   linewidth=0.5, zorder=3)
        ax.annotate(f'{np.median(v):.3f}', (x, 1.02), ha='center', fontsize=7, color=INK, annotation_clip=False,
                    xycoords=('data', 'axes fraction'))
    ax.set_xticks(pos, [m.replace('-Linear', '').replace('-GMR', '').replace('Direct-', 'Direct-\n')
                        if m not in BASE else m.replace('Direct-', 'Direct-\n') for m in MODELS])
    for x, name in ((1, 'Linear'), (4.6, 'GMR'), (7.7, 'baselines')):
        ax.annotate(name, (x, -0.24), xycoords=('data', 'axes fraction'), ha='center', fontsize=8, color=INK2)
    ax.set_ylabel('R² (original tempo)')
    lo = np.floor(d.R2.min() * 10) / 10
    ax.set_ylim(max(lo, -0.6), 1.0)
    ax.set_title('Original-tempo R² of 38 units; numbers = medians', pad=14)
    save(fig, 'figD_main_r2', labelled(d[d.model.isin(MODELS)][['unit', 'participant', 'task', 'c_hand', 'model', 'R2',
                                                                 'RMSE', 'n_frames']]))


def fig_e(units: pd.DataFrame):
    g = units.groupby(['model', 'tempo']).R2
    s = pd.DataFrame({'median': g.median(), 'q25': g.quantile(0.25), 'q75': g.quantile(0.75)}).reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
    x = np.arange(len(EV.TEMPOS))
    groups = (('Linear', MODELS[0:3]), ('GMR', MODELS[3:6]), ('Baselines', MODELS[6:8]))
    for a, (name, ms) in zip(ax, groups):
        for j, m in enumerate(ms):
            r = s[s.model == m].set_index('tempo').reindex(list(EV.TEMPOS))
            if r['median'].isna().all():
                continue
            off = (j - (len(ms) - 1) / 2) * 0.08
            mk = BASE[m][1] if m in BASE else 'o'
            a.errorbar(x + off, r['median'], yerr=[r['median'] - r.q25, r.q75 - r['median']], color=color_of(m),
                       marker=mk, ms=4, lw=1.4, elinewidth=0.8, capsize=0, label=m)
        a.set_xticks(x, [TEMPO_LABEL[t].replace(' ', '\n', 1) for t in EV.TEMPOS])
        a.set_title(name)
    ax[0].set_ylabel('R² (median, IQR)')
    handles = ([plt.Line2D([], [], color=c, marker='o', ms=4, lw=1.4) for c in STRUCT.values()]
               + [plt.Line2D([], [], color=c, marker=mk, ms=4, lw=1.4) for c, mk in BASE.values()])
    fig.legend(handles, list(STRUCT) + list(BASE), loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.17))
    save(fig, 'figE_tempo', s[s.model.isin(MODELS)])


def fig_f(units: pd.DataFrame, unit: str) -> str:
    z = np.load(C.out_root() / 's7' / 'pred' / f'{unit}.npz')
    ids = [str(t) for t in z['trial_ids']]
    r2 = []
    for t in ids:
        m = z[f'{t}_none_mask']
        r2.append(EV.r2_rmse(z[f'{t}_none_y'][m], z[f'{t}_none_pred_Staged-T-Linear'][m])[0])
    tid = ids[int(np.argsort(r2)[len(r2) // 2])]
    show = ['Direct-Linear', 'Staged-T-Linear', 'Staged-rel-Linear', 'Direct-LSTM']
    fig, ax = plt.subplots(3, 2, figsize=(W2, 3.6), sharex='col', gridspec_kw={'height_ratios': [2.2, 0.6, 0.6]})
    rows = []
    for c, w in enumerate(('none', 'pause')):
        key = f'{tid}_{w}'
        y, m = z[f'{key}_y'], z[f'{key}_mask']
        t = np.arange(len(y)) / 30.0
        a = ax[0, c]
        a.plot(t, np.where(m, y, np.nan), color=INK, lw=2.0, label='y (offline target)')
        for name in show:
            if f'{key}_pred_{name}' not in z.files:
                continue
            p = z[f'{key}_pred_{name}']
            ls = '--' if name in BASE else '-'
            a.plot(t, p, color=color_of(name), lw=1.2, ls=ls, label=name)
            rows += [{'tempo': w, 'series': name, 't_s': a_, 'value': float(b)} for a_, b in zip(t, p)]
        rows += [{'tempo': w, 'series': 'y', 't_s': a_, 'value': float(b), 'scored': bool(s_)}
                 for a_, b, s_ in zip(t, y, m)]
        if w == 'pause':
            with np.load(C.out_root() / 's8' / f'{unit}.npz') as s8:
                src = s8[f't{ids.index(tid)}_pause_src']
            held = np.flatnonzero(np.r_[False, np.diff(src) == 0])
            if len(held):
                for b_ in (ax[0, c], ax[1, c], ax[2, c]):
                    b_.axvspan(t[held[0] - 1], t[held[-1]], color=GRID, lw=0, zorder=0)
        a.set_title(f'({"ab"[c]}) {trial_label(tid)}, {TEMPO_LABEL[w].lower()}'
                    + (' (shaded: held frames)' if w == 'pause' else ''))
        for r_, p in ((1, 'T'), (2, 'rel')):
            g = z[f'{key}_gamma_{p}'].astype(float)
            k = g.shape[1]
            ax[r_, c].stackplot(t, g.T, colors=[RAMP[int(np.round(j * 4 / max(k - 1, 1)))] for j in range(k)], lw=0)
            ax[r_, c].set_ylim(0, 1)
            ax[r_, c].set_yticks([0, 1])
            ax[r_, c].grid(False)
            ax[r_, c].set_ylabel(f'γ {p}', rotation=0, ha='right', va='center')
            rows += [{'tempo': w, 'series': f'gamma_{p}_{j + 1}', 't_s': a_, 'value': float(b)}
                     for j in range(k) for a_, b in zip(t, g[:, j])]
        ax[2, c].set_xlabel('time (s)')
    ax[0, 0].set_ylabel('y (palm lengths)')
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.1))
    save(fig, 'figF_example', pd.DataFrame(rows))
    return tid


AMP_COLOR = {100.0: RAMP[4], 50.0: RAMP[1]}         # O1: amplitude is ordinal, the blue ramp (dark = higher)


def amp_color(hi: float) -> str:
    return AMP_COLOR.get(float(hi), RAMP[2])


def fig_o1():
    """Glove characterisation (PO2): example traces of each amplitude and the cycle profile; values from
    scripts/po2_glove_char.py."""
    src = C.out_root() / 'po2'
    tr = pd.read_csv(src / 'traces.csv')
    pr = pd.read_csv(src / 'profile.csv')
    amps = [a for a in sorted(tr.hi_kpa.unique(), reverse=True) if a in AMP_COLOR]
    tr, pr = tr[tr.hi_kpa.isin(amps)], pr[pr.hi_kpa.isin(amps)]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.4), sharey=True, gridspec_kw={'width_ratios': [2.1, 1]})
    dash = (0, (4, 2))
    for hi in amps:
        col = amp_color(hi)
        lab = f'0–{hi:g} kPa'
        c = tr[(tr.hi_kpa == hi) & (tr.signal == 'command')]
        m = tr[(tr.hi_kpa == hi) & (tr.signal == 'measured')]
        ax[0].plot(c.t_s, c.kpa, color=INK2, lw=0.9, ls=dash, zorder=2)
        ax[0].plot(m.t_s, m.kpa, color=col, lw=1.4, zorder=3, label=f'measured, {lab}')
        p = pr[pr.hi_kpa == hi]
        ax[1].fill_between(p.t_in_cycle_s, p.meas_min_kpa, p.meas_max_kpa, color=col, alpha=0.25, lw=0, zorder=1)
        ax[1].plot(p.t_in_cycle_s, p.cmd_kpa, color=INK2, lw=0.9, ls=dash, zorder=2)
        ax[1].plot(p.t_in_cycle_s, p.meas_mean_kpa, color=col, lw=1.4, zorder=3)
    ax[0].plot([], [], color=INK2, lw=0.9, ls=dash, label='command')
    ax[0].set_xlabel('time (s)')
    ax[0].set_ylabel('pressure (kPa)')
    ax[0].set_title('(a) Sine command, period 4 s: cycles 2–4 of one test per amplitude')
    ax[1].set_xlabel('time within the cycle (s)')
    n = sorted({int(v) for v in pr.cycles})
    ax[1].set_title(f"(b) One cycle: mean and range of {' / '.join(map(str, n))} cycles")
    top = max(tr.kpa.max(), pr.meas_max_kpa.max())
    ax[0].set_ylim(0, np.ceil((top + 22) / 10) * 10)
    ax[1].set_xlim(0, pr.t_in_cycle_s.max())
    ax[0].legend(loc='upper left', ncol=3)
    fig.tight_layout(w_pad=1.0)
    data = pd.concat([tr.assign(panel='a'), pr.assign(panel='b')], ignore_index=True)
    save(fig, 'figO1_glove_sine', data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('figs', nargs='*', choices=['O1'], help='only these figures (default: all)')
    a = ap.parse_args()
    style()
    if a.figs:
        fig_o1()
        print('->', sorted(p.name for p in FIG.glob('figO1*')))
        return
    units = pd.read_csv(C.out_root() / 's7' / 'units.csv')
    unit = typical_unit(units)
    fig_a(unit)
    fig_b(unit)
    fig_c()
    fig_d(units)
    fig_e(units)
    tid = fig_f(units, unit)
    json.dump({'typical_unit': unit, 'typical_unit_label': unit_label(unit),
               'rule': 'Direct-Linear original-tempo R2 closest to the 38-unit median',
               'example_trial': tid, 'example_trial_label': trial_label(tid),
               'example_rule': 'median per-trial Staged-T-Linear R2 of the typical unit',
               'palette': {'structures': STRUCT, 'baselines': {k: v[0] for k, v in BASE.items()}, 'phases': RAMP}},
              open(FIG / 'params.json', 'w'), indent=2)
    if (C.out_root() / 'po2' / 'traces.csv').exists():
        fig_o1()
    print('typical unit', unit, 'example trial', tid, '->', sorted(p.name for p in FIG.glob('*.png')))


if __name__ == '__main__':
    main()

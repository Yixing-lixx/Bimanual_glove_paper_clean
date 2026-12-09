"""S11: paper figures A-F (tasks.md T14, T14.a) and online figures O1 (PO2), O3-O7 (PO3) as pdf and png, each with
its data as csv, in p/figures/.

    A  target: (a, b) y of a typical unit, all trials over linearly normalised time and on the DBA template axis;
       (c-e) the 5 candidate targets over the 38 units: consistency, roughness, noise ceiling (CT11-1d, CT11-2)
    B  segmentation example: rel and T labels of every trial of the typical unit, with y
    C  rel vs T over the 38 units: AMI(rel, T) per unit and online tracking rate (paired); no eta2 (CT12-2b)
    D  main result: original-tempo R2 of the 8 models (unit points and box)
    E  tempo robustness: median R2 and interquartile range of each model under the 4 tempos
    F  example prediction: one held-out trial of the typical unit, y and the Linear models' predictions with the
       Direct-LSTM and the phase posteriors; original tempo and pause
    O1 glove characterisation (PO2, CPO2-2a): (a) cycles 2-4 of the example sine test of each amplitude, command and
       measured pressure; (b) the cycle profile, mean and range of the measured pressure over all used cycles
    O3 online evaluation (PO3, CO9-1c): success rate of the 8 models per task, k/n beside each point, terminated
       models hollow
    O4, O5 online example, BP / BO: (a) 3-4 video frames of one trial cropped to the hands, with the c hand
       (MediaPipe) and the a-wrist patch as the control page drew them; (b) y-hat (left axis) and the command and
       measured pressure (right axis) over the trial, the frame times marked
    O6, O7 the command pressure of the 10 counted trials of each chosen 10 / 10 model (one panel each), BP / BO,
       aligned at the start of closing or over the trial's duration, with the median
    O4-O7 are drafts in <BG_OUT>/po3/drafts/ (kept apart from p/figures/: the frames show the participant's hands) until
    scripts/po3_eval.py has run with --confirmed (tasks.md PO3); the drafts of O6, O7 show each model with both time
    axes.
Typical unit: the unit whose original-tempo Direct-Linear R2 is closest to the median over the 38 units; example
trial (F): the unit's trial with the median per-trial Staged-T-Linear R2. Palette, fonts and sizes: p/style.py.
Tasks, units and trials are shown as BP / BO, 'P3-BP-cL', 'P3-BP-01' (CT14-3, p/style.py); the data csv keep the
internal ids (bp / cs, 'p3_bp_cL') and add the display name as label / unit_label / task_label.
Presentation only (CT14-2): every value is read from the analysis outputs below.

Input:  <BG_OUT>/s7/units.csv, pred/, <BG_OUT>/s8/<unit>.npz, <BG_OUT>/s9/targets/aligned/, <BG_OUT>/s9/segmentation/;
        O1: <BG_OUT>/po2/traces.csv, profile.csv (scripts/po2_glove_char.py)
        O3: results/online/eval_summary.csv; O4-O7: <BG_OUT>/po3/ (scripts/po3_eval.py)
Output: p/figures/fig{A..F}_*.pdf / .png / _data.csv, p/figures/params.json; p/figures/figO1_glove_sine.*,
        figO3_success.*, figO4_online_example_bp.*, figO5_online_example_bo.*, figO6_commands_bp.*,
        figO7_commands_bo.*

Every explanation needed to read a figure is drawn in it (legends, axis labels, scale bar, text; T14.c); captions
only add to it.

Run:  python p/figures.py                 (every figure; O1 / O3-O7 when po2_glove_char.py / po3_eval.py have run)
      python p/figures.py B C F O1 O3    (only the named figures)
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
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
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


def save(fig, name: str, data: pd.DataFrame, folder: Path = None):
    folder = folder or FIG
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(folder / f'{name}.png', bbox_inches='tight')
    data.to_csv(folder / f'{name}_data.csv', index=False)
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


def phase_color(j: int, k: int) -> str:
    """Colour of phase j (0-based) of k: the ordinal blue ramp, light to dark (figures B, F)."""
    return RAMP[int(np.round(j * 4 / max(k - 1, 1)))]


def fig_b(unit: str):
    with np.load(C.out_root() / 's9' / 'segmentation' / 'labels' / f'{unit}.npz') as z:
        ids, k = [str(t) for t in z['trial_ids']], int(z['k'])
        lab = {t: (z[f'{t}_rel'], z[f'{t}_T'], z[f'{t}_y'], z[f'{t}_mask']) for t in ids}
    yall = np.concatenate([v[2][v[3]] for v in lab.values()])
    lo, hi = np.percentile(yall, [1, 99])
    fig, ax = plt.subplots(figsize=(W2, 0.32 * len(ids) + 0.7))
    rows = []
    halo = [pe.Stroke(linewidth=2.2, foreground=INK), pe.Normal()]
    for r, tid in enumerate(ids):
        rel, T, y, m = lab[tid]
        y0 = len(ids) - 1 - r
        bands(ax, rel, y0 + 0.49, 0.41, k)
        bands(ax, T, y0 + 0.04, 0.41, k)
        t = (np.arange(len(y)) + 0.5) / len(y)
        ys = y0 + 0.04 + 0.86 * np.clip((y - lo) / (hi - lo), 0, 1)
        ax.plot(t, np.where(m, ys, np.nan), color='white', lw=0.9, path_effects=halo)
        rows += [{'trial_id': tid, 'label': trial_label(tid), 't_norm': a, 'rel': int(b), 'T': int(c), 'y': float(d),
                  'scored': bool(e)}
                 for a, b, c, d, e in zip(t, rel, T, y, m)]
    n = len(ids)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n)
    ax.set_yticks(np.arange(n) + 0.5, [t.split('_')[-1] for t in ids[::-1]])
    ax.tick_params(axis='y', pad=16)                         # room for the rel / T names of the first row
    ax.grid(False)
    ax.set(xlabel='normalised time', ylabel='trial')
    ax.set_title(f'{unit_label(unit)}, k = {k}', loc='left')
    tr = ax.get_yaxis_transform()                            # x in axes fraction, y in data
    for yy, name in ((n - 1 + 0.695, 'rel'), (n - 1 + 0.245, 'T')):
        ax.text(-0.006, yy, name, transform=tr, ha='right', va='center', fontsize=7, color=INK)
    # y scale of every row: bottom to top of a row's line area = the unit's 1st to 99th percentile of scored y
    sc = ax.twinx()
    sc.set_ylim(0, n)
    sc.grid(False)
    sc.spines['right'].set_visible(True)
    sc.spines['right'].set_bounds(n - 1 + 0.04, n - 1 + 0.90)
    sc.set_yticks([n - 1 + 0.04, n - 1 + 0.47, n - 1 + 0.90], [f'{v:.1f}' for v in (lo, (lo + hi) / 2, hi)])
    ax.set_title('scale at right: y (palm lengths), the same in every row', loc='right', color=INK2, fontsize=7)
    phases = tuple(plt.Rectangle((0, 0), 1, 1, color=phase_color(j, k), lw=0) for j in range(k))
    blank = plt.Rectangle((0, 0), 1, 1, alpha=0)
    line = plt.Line2D([], [], color='white', lw=0.9, path_effects=halo)
    ax.legend([phases, blank, blank, line, blank],
              [f'phases 1–{k} (light → dark)', 'upper band of a row: rel (bimanual ordered segmentation)',
               'lower band of a row: T (equal-time split)',
               'white line: target y (hand a thumb–four-finger distance / palm length)',
               'gap in the line = hand a not detected'],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, ncol=2, loc='upper left',
              bbox_to_anchor=(-0.045, -0.07), handlelength=3.2, columnspacing=1.5)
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
    a.tick_params(axis='x', bottom=False)
    a.spines['bottom'].set_visible(False)       # no x quantity: the points are only spread sideways
    a.set_xlim(-0.5, 0.75)
    a.set_ylim(0, 1)
    a.set_ylabel('AMI(rel, T)')
    a.set_title(f'{len(seg)} units (points jittered)')
    a = ax[1]
    q = ('track_T', 'track_rel')
    for _, r in seg.iterrows():
        a.plot([0, 1], [r[q[0]], r[q[1]]], color=AXIS, lw=0.6, zorder=1)
    for x, col, c in ((0, q[0], STRUCT['Staged-T']), (1, q[1], STRUCT['Staged-rel'])):
        a.scatter(np.full(len(seg), x), seg[col], s=14, color=c, edgecolor='white', linewidth=0.6, zorder=2)
        a.plot([x - 0.18, x + 0.18], [seg[col].median()] * 2, color=INK, lw=2.0, zorder=3)
        a.annotate(f'{seg[col].median():.2f}', (x + 0.2, seg[col].median()), va='center', fontsize=7, color=INK)
    better = int((seg[q[1]] > seg[q[0]]).sum())
    a.set_xticks([0, 1], ['Staged-T\n(gate T)', 'Staged-rel\n(gate rel)'])
    a.set_xlim(-0.4, 1.55)
    low = float(seg[list(q)].min().min())
    a.set_ylim(low - 0.09, 1.01)
    a.set_ylabel('online tracking rate')
    a.set_title(f'rel > T in {better}/{len(seg)} units')
    a.text(1.53, low - 0.085, 'share of frames where the\nonline phase = offline label;\nline = same unit', ha='right',
           va='bottom', fontsize=6.5, color=INK2, linespacing=1.1)
    fig.tight_layout(w_pad=1.2)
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


def example_trial(unit: str) -> str:
    """Example trial of figure F: the unit's trial with the median per-trial Staged-T-Linear R2."""
    z = np.load(C.out_root() / 's7' / 'pred' / f'{unit}.npz')
    ids = [str(t) for t in z['trial_ids']]
    r2 = []
    for t in ids:
        m = z[f'{t}_none_mask']
        r2.append(EV.r2_rmse(z[f'{t}_none_y'][m], z[f'{t}_none_pred_Staged-T-Linear'][m])[0])
    return ids[int(np.argsort(r2)[len(r2) // 2])]


def fig_f(units: pd.DataFrame, unit: str) -> str:
    z = np.load(C.out_root() / 's7' / 'pred' / f'{unit}.npz')
    ids = [str(t) for t in z['trial_ids']]
    tid = example_trial(unit)
    show = ['Direct-Linear', 'Staged-T-Linear', 'Staged-rel-Linear', 'Direct-LSTM']
    gates = (('T', 'Staged-T gate (phases of T)'), ('rel', 'Staged-rel gate (phases of rel)'))
    fig, ax = plt.subplots(3, 2, figsize=(W2, 4.0), sharex='col', gridspec_kw={'height_ratios': [2.2, 0.8, 0.8]})
    rows = []
    k = 1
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
            a.plot(t, p, color=color_of(name), lw=1.2, ls=ls, label=f'ŷ {name}')
            rows += [{'tempo': w, 'series': name, 't_s': a_, 'value': float(b)} for a_, b in zip(t, p)]
        rows += [{'tempo': w, 'series': 'y', 't_s': a_, 'value': float(b), 'scored': bool(s_)}
                 for a_, b, s_ in zip(t, y, m)]
        a.set_title(f'({"ab"[c]}) {trial_label(tid)}, {TEMPO_LABEL[w].lower()}')
        for r_, (p, name) in zip((1, 2), gates):
            g = z[f'{key}_gamma_{p}'].astype(float)
            k = g.shape[1]
            ax[r_, c].stackplot(t, g.T, colors=[phase_color(j, k) for j in range(k)], lw=0)
            ax[r_, c].set_ylim(0, 1.42)                    # the stack fills 0-1; the white band above holds the name
            ax[r_, c].set_yticks([0, 1])
            ax[r_, c].spines['left'].set_bounds(0, 1)
            ax[r_, c].grid(False)
            ax[r_, c].text(0.0, 1.0, name, transform=ax[r_, c].transAxes, ha='left', va='top', fontsize=7,
                           color=INK)
            rows += [{'tempo': w, 'series': f'gamma_{p}_{j + 1}', 't_s': a_, 'value': float(b)}
                     for j in range(k) for a_, b in zip(t, g[:, j])]
        if w == 'pause':
            with np.load(C.out_root() / 's8' / f'{unit}.npz') as s8:
                src = s8[f't{ids.index(tid)}_pause_src']
            held = np.flatnonzero(np.r_[False, np.diff(src) == 0])
            if len(held):
                t0, t1 = t[held[0] - 1], t[held[-1]]
                ax[0, c].axvspan(t0, t1, color=GRID, lw=0, zorder=0)
                for r_ in (1, 2):                          # over the stack: a light veil, hatched
                    ax[r_, c].fill_between([t0, t1], 0, 1, facecolor=(1, 1, 1, 0.45), edgecolor=INK2, hatch='////',
                                           lw=0, zorder=3)
                ax[0, c].text((t0 + t1) / 2, 0.98, 'pause:\nframes held', transform=ax[0, c].get_xaxis_transform(),
                              ha='center', va='top', fontsize=7, color=INK2, linespacing=1.0)
        ax[2, c].set_xlabel('time (s)')
    ax[0, 0].set_ylabel('y (palm lengths)')
    ax[1, 0].set_ylabel('phase posterior γ')
    p1, p2 = ax[1, 0].get_position(), ax[2, 0].get_position()
    ax[0, 0].yaxis.set_label_coords(-0.1, 0.5)
    ax[1, 0].yaxis.set_label_coords(-0.1, ((p1.y1 + p2.y0) / 2 - p1.y0) / p1.height)
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.07), handlelength=2.4, columnspacing=1.2)
    phases = [plt.Rectangle((0, 0), 1, 1, color=phase_color(j, k), lw=0) for j in range(k)]
    fig.legend(phases, [f'phase {j + 1}' for j in range(k)], loc='lower center', ncol=k, bbox_to_anchor=(0.5, -0.135),
               title='γ rows, stacked: probability of each phase from the online HMM (sums to 1)',
               title_fontsize=7)
    save(fig, 'figF_example', pd.DataFrame(rows))
    return tid


ONLINE = ('O1', 'O3', 'O4', 'O5', 'O6', 'O7')
FIGS = ('A', 'B', 'C', 'D', 'E', 'F') + ONLINE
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


# ------------------------------------------------------------------ online evaluation (PO3)

PO3 = C.out_root() / 'po3'
DRAFTS = PO3 / 'drafts'                              # figures O4-O7 until the user has confirmed them (tasks.md PO3)
CIRCLED = '①②③④⑤⑥'
HAND_COLOR = {'c': '#28a0e6', 'a': '#ff8c28', 'patch': '#e60000'}     # as the control page draws them (vision.py)
HAND_CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
SUCCESS_DEF = {'bp': 'object passed and placed, no drop, no help', 'cs': 'cap unscrewed and removed, no help'}
P_CMD_COLOR, P_MEAS_COLOR = INK, '#9c9c9c'


def po3_params() -> dict:
    return json.load(open(PO3 / 'params.json', encoding='utf-8'))


def fig_o3():
    """Success counts of the 8 models per task (formal sessions); values from scripts/po3_eval.py."""
    d = pd.read_csv(C.RESULTS / 'online' / 'eval_summary.csv')
    d = d[d.in_paper]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.75), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, task in zip(axes, ('bp', 'cs')):
        r = d[d.task == task].set_index('model').reindex(MODELS)
        for yi, m in zip(y, MODELS):
            v = r.loc[m]
            if pd.isna(v.counted) or v.counted == 0:
                continue
            col = color_of(m)
            mk = BASE[m][1] if m in BASE else 'o'
            ax.plot([0, v.rate], [yi, yi], color=col, lw=1.2, solid_capstyle='butt', zorder=2)
            ax.scatter([v.rate], [yi], s=36, marker=mk, zorder=3, linewidth=1.3,
                       facecolor='white' if v.terminated else col, edgecolor=col)
            txt = f'{int(v.success)}/{int(v.counted)}' + ('  terminated' if v.terminated else '')
            ax.annotate(txt, (v.rate, yi), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7,
                        color=INK)
        ax.set_xlim(-0.02, 1.38)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '0.25', '0.5', '0.75', '1'])
        ax.set_xlabel('success rate (successes / n)')
        ax.set_title(f'({"ab"[task == "cs"]}) {task_label(task)}: success = {SUCCESS_DEF[task]}', fontsize=7.5)
        ax.grid(axis='y', visible=False)
        ax.axhline(4.5, color=GRID, lw=0.8)
        ax.axhline(1.5, color=GRID, lw=0.8)
    axes[0].set_yticks(y, MODELS)
    axes[0].set_ylim(-0.6, len(MODELS) - 0.4)
    handles = [plt.Line2D([], [], ls='', marker='o', ms=6, mfc=INK2, mec=INK2),
               plt.Line2D([], [], ls='', marker='o', ms=6, mfc='white', mec=INK2, mew=1.3)]
    fig.legend(handles, ['n = 10 counted trials', 'terminated: 0 successes in the first 5 (n = 5)'],
               loc='lower center', ncol=2, bbox_to_anchor=(0.55, -0.075))
    fig.text(0.55, -0.12, 'n = counted pressurised trials (marked success or failure; void trials not counted). '
                          'Participant p2.', ha='center', fontsize=7, color=INK2)
    fig.tight_layout(w_pad=1.5)
    save(fig, 'figO3_success', d[['session', 'task', 'task_label', 'model', 'success', 'counted', 'rate', 'terminated',
                                  'void', 'estop']])


def circled(k: int) -> str:
    return CIRCLED[k - 1] if 1 <= k <= len(CIRCLED) else str(k)


def draw_hand(ax, pts: np.ndarray, color: str):
    outline = [pe.Stroke(linewidth=2.2, foreground='black', alpha=0.55), pe.Normal()]
    for i, j in HAND_CONNECTIONS:
        ax.plot(pts[[i, j], 0], pts[[i, j], 1], color=color, lw=1.0, path_effects=outline, solid_capstyle='round')
    ax.scatter(pts[:, 0], pts[:, 1], s=3, color=color, zorder=3, linewidth=0)


EVENT_DEF = {'open': '0.3 s after the go', 'close': 'command first above 50 % of p_max',
             'peak': 'measured maximum', 'release': 'then command first below 50 % of p_max'}


def event_text(events) -> str:
    """The frame times' definitions, one line; the 'grasp' rule's three share one sentence."""
    if 'grasp' in events.values:
        rest = [(k, e) for k, e in events.items() if e not in ('grasp', 'hold', 'grasp_end')]
        ks = ''.join(circled(k) for k, e in events.items() if e in ('grasp', 'hold', 'grasp_end'))
        names = [e for e in events.values if e in ('grasp', 'hold', 'grasp_end')]
        span = (('start, middle and end' if len(names) == 3 else 'start and end')
                + ' of the longest stretch with the command above 50 % of p_max')
        return '   '.join([f'{circled(k)} {EVENT_DEF[e]}' for k, e in rest] + [f'{ks} {span}'])
    return '   '.join(f'{circled(k)} {EVENT_DEF.get(e, e)}' for k, e in events.items())


def fig_online_example(task: str, draft: bool):
    """Figure O4 (BP) / O5 (BO): video frames of one trial with the overlay, then y-hat and pressure over time."""
    import matplotlib.image as mpimg
    par = po3_params()['example'][task]
    fr = pd.read_csv(PO3 / f'example_{task}_frames.csv')
    ov = pd.read_csv(PO3 / f'example_{task}_overlay.csv')
    tr = pd.read_csv(PO3 / f'example_{task}_trace.csv')
    n = len(fr)
    w, h = fr.x1[0] - fr.x0[0], fr.y1[0] - fr.y0[0]
    # layout in inches (user, 2026-12-09: larger frames, flatter plot): the frames span the whole width, the plot
    # keeps room for its two y labels
    gap, plot_h, bottom, mid, top = 0.05, 1.2, 0.75, 0.62, 0.42
    fw = (W2 - (n - 1) * gap) / n
    img_h = fw * h / w
    H = bottom + plot_h + mid + img_h + top
    fig = plt.figure(figsize=(W2, H))
    for k, r in fr.iterrows():
        ax = fig.add_axes([k * (fw + gap) / W2, (bottom + plot_h + mid) / H, fw / W2, img_h / H])
        img = mpimg.imread(PO3 / r.file)
        ax.imshow(img)                                   # png of the video, RGB (cv2 wrote it from BGR)
        o = ov[ov.k == r.k]
        for part in ('a', 'c'):
            q = o[o.part == part].sort_values('joint')
            if len(q) == 21:
                draw_hand(ax, q[['x', 'y']].values, HAND_COLOR[part])
        q = o[o.part == 'patch']
        if len(q):
            ax.scatter(q.x, q.y, s=60, facecolor='none', edgecolor=HAND_COLOR['patch'], linewidth=1.4, zorder=4,
                       path_effects=[pe.Stroke(linewidth=2.6, foreground='white'), pe.Normal()])
        ax.set_title(f'{circled(r.k)}  {r.t_frame_s:.2f} s', loc='left', fontsize=7.5, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if k == 0:
            ax.annotate('(a) Video frames of the trial, cropped to the hands, with what the control page drew',
                        (0, 1), xycoords='axes fraction', xytext=(0, 14), textcoords='offset points', fontsize=7.5,
                        va='bottom')
    leg = [plt.Line2D([], [], color=HAND_COLOR['c'], lw=1.2, marker='.', ms=3, label='c hand (MediaPipe)'),
           plt.Line2D([], [], ls='', marker='o', ms=6, mfc='none', mec=HAND_COLOR['patch'], mew=1.4,
                      label='a wrist (colour patch)')]
    if (ov.part == 'a').any():
        leg.insert(1, plt.Line2D([], [], color=HAND_COLOR['a'], lw=1.2, label='a hand (MediaPipe, when found)'))
    ax = fig.add_axes([0.55 / W2, bottom / H, (W2 - 1.15) / W2, plot_h / H])
    y = tr[tr.signal == 'y_hat']
    col = color_of(par['model'])
    ax.plot(y.t_s, y.value, color=col, lw=1.3, label=f"ŷ, {par['model']}")
    ax.set_ylabel('ŷ, a-hand opening (palm lengths)')
    ax.set_xlabel('time from the go (s)')
    ax2 = ax.twinx()
    c = tr[tr.signal == 'p_cmd']
    m = tr[tr.signal == 'p_meas']
    ax2.plot(c.t_s, c.value, color=P_CMD_COLOR, lw=1.1, label='command')
    ax2.step(m.t_s, m.value, where='post', color=P_MEAS_COLOR, lw=1.0, label='measured (ADC, last reply held)')
    p_max = par['p_max_kpa']
    ax2.axhline(0.5 * p_max, color=AXIS, lw=0.8, ls=(0, (2, 2)), label=f'50 % of p_max = {0.5 * p_max:g} kPa')
    ax2.set_ylabel('pressure (kPa)')
    ax2.spines['right'].set_visible(True)
    ax2.grid(False)
    top = np.nanmax([m.value.max(), c.value.max()])
    ax2.set_ylim(0, top * 1.22)
    yl = ax.get_ylim()
    ax.set_ylim(yl[0], yl[1] + (yl[1] - yl[0]) * 0.22)
    t_end = max(y.t_s.max(), c.t_s.max())
    ts = fr.t_frame_s.values
    near = np.diff(ts) < 0.03 * t_end                    # labels of frames this close are pushed apart
    shift = np.zeros(len(ts))
    shift[1:][near] += 5
    shift[:-1][near] -= 5
    for (_, r), dx in zip(fr.iterrows(), shift):
        ax.axvline(r.t_frame_s, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.annotate(circled(r.k), (r.t_frame_s, 1.0), xycoords=('data', 'axes fraction'), xytext=(dx, 2),
                    textcoords='offset points', ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_xlim(0, t_end)
    defs = event_text(fr.set_index('k').event)
    ax.set_title(f"(b) {task_label(task)}, {par['model']}, one successful trial ({par['duration_s']:.1f} s)\n{defs}",
                 fontsize=7, loc='left', pad=12)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2 + leg, l1 + l2 + [x.get_label() for x in leg], loc='upper center', ncol=3, fontsize=6.5,
              bbox_to_anchor=(0.5, -0.3))
    name = {'bp': 'figO4_online_example_bp', 'cs': 'figO5_online_example_bo'}[task]
    data = pd.concat([tr.assign(part='trace'), fr.assign(part='frame'), ov.rename(columns={'part': 'overlay'})
                      .assign(part='overlay')], ignore_index=True).assign(task=task, task_label=task_label(task),
                                                                          session=par['session'], trial=par['trial'])
    save(fig, name, data, DRAFTS if draft else None)
    return name


def commands_panel(ax, cm: pd.DataFrame, md: pd.DataFrame, model: str, align: str, p_max: float, task: str,
                   tag: str = ''):
    col = color_of(model)
    x = 't_rel_s' if align == 'close' else 't_norm'
    d = cm[cm.model == model]
    for _, g in d.groupby('trial'):
        ax.plot(g[x], g.p_cmd_kpa, color=col, lw=0.6, alpha=0.45)
    m = md[(md.model == model) & (md['align'] == align)]
    ax.plot(m.x, m.median_kpa, color=INK, lw=1.8, label='median over trials')
    ax.axhline(0.5 * p_max, color=AXIS, lw=0.8, ls=(0, (2, 2)), label=f'50 % of p_max = {0.5 * p_max:g} kPa')
    if align == 'close':
        ax.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 2)))
        ax.set_xlabel('time from the start of closing (s)')
        how = 't = 0: command first above 50 % of p_max'
    else:
        ax.set_xlabel('time / trial duration')
        ax.set_xlim(0, 1)
        how = 'time normalised to each trial (go to stop)'
    n = d.trial.nunique()
    k = int((d.drop_duplicates('trial')['mark'] == 'success').sum())
    ax.set_title(f'{tag}{task_label(task)}, {model}: n = {n} trials, {k} successful\n{how}; p_max {p_max:g} kPa',
                 fontsize=7, loc='left')
    ax.set_ylabel('command pressure (kPa)')
    ax.set_ylim(0, p_max * 1.08)
    ax.plot([], [], color=col, lw=0.6, alpha=0.7, label='one trial')
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(x) for x in ('one trial', 'median over trials', f'50 % of p_max = {0.5 * p_max:g} kPa')]
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc='upper center', bbox_to_anchor=(0.5, -0.3),
              ncol=3, fontsize=6.5)


def fig_commands(task: str, draft: bool):
    """Figure O6 (BP) / O7 (BO): the command pressure of the counted trials of each chosen 10 / 10 model, overlaid,
    one panel per model."""
    par = po3_params()
    cm = pd.read_csv(PO3 / f'commands_{task}.csv')
    md = pd.read_csv(PO3 / f'commands_{task}_median.csv')
    p_max = par['example'][task]['p_max_kpa']
    name = {'bp': 'figO6_commands_bp', 'cs': 'figO7_commands_bo'}[task]
    models = par['commands'][task]['models']
    if draft:                                        # every chosen model x both alignments, for the user to choose
        fig, axes = plt.subplots(len(models), 2, figsize=(W2, 2.4 * len(models)), squeeze=False)
        for i, model in enumerate(models):
            for j, align in enumerate(('close', 'norm')):
                commands_panel(axes[i, j], cm, md, model, align, p_max, task)
        fig.tight_layout(h_pad=1.2)
        save(fig, name, cm, DRAFTS)
        return name
    fig, axes = plt.subplots(1, len(models), figsize=(W2 if len(models) > 1 else W1, 2.6), squeeze=False,
                             sharey=True)
    for j, model in enumerate(models):
        commands_panel(axes[0, j], cm, md, model, par['align'], p_max, task, f'({"abcd"[j]}) ' if len(models) > 1
                       else '')
        if j:
            axes[0, j].set_ylabel('')
    fig.tight_layout(w_pad=1.5)
    save(fig, name, pd.concat([cm[cm.model.isin(models)].assign(part='trial'),
                               md[md.model.isin(models) & (md['align'] == par['align'])].assign(part='median')],
                              ignore_index=True))
    return name


def fig_online(want: set):
    """Figures O3-O7 from scripts/po3_eval.py; O4-O7 into <BG_OUT>/po3/drafts/ until params.json says confirmed."""
    out = []
    if 'O3' in want and (C.RESULTS / 'online' / 'eval_summary.csv').exists():
        fig_o3()
        out.append('figO3_success')
    if not (PO3 / 'params.json').exists():
        return out
    par = po3_params()
    draft = not par.get('confirmed')
    for f, task in (('O4', 'bp'), ('O5', 'cs')):
        if f in want:
            out.append(('drafts/' if draft else '') + fig_online_example(task, draft))
    for f, task in (('O6', 'bp'), ('O7', 'cs')):
        if f in want and par['commands'][task]['models']:
            out.append(('drafts/' if draft else '') + fig_commands(task, draft))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('figs', nargs='*', choices=list(FIGS), help='only these figures (default: all)')
    a = ap.parse_args()
    style()
    want = set(a.figs or FIGS)
    if want <= set(ONLINE):
        if 'O1' in want:
            fig_o1()
        print('->', sorted(p.name for p in FIG.glob('figO1*') if 'O1' in want), fig_online(want))
        return
    units = pd.read_csv(C.out_root() / 's7' / 'units.csv')
    unit = typical_unit(units)
    draw = {'A': lambda: fig_a(unit), 'B': lambda: fig_b(unit), 'C': fig_c, 'D': lambda: fig_d(units),
            'E': lambda: fig_e(units)}
    for f in 'ABCDE':
        if f in want:
            draw[f]()
    tid = fig_f(units, unit) if 'F' in want else None
    if tid is None:                                          # the example trial of params.json without drawing F
        tid = example_trial(unit)
    json.dump({'typical_unit': unit, 'typical_unit_label': unit_label(unit),
               'rule': 'Direct-Linear original-tempo R2 closest to the 38-unit median',
               'example_trial': tid, 'example_trial_label': trial_label(tid),
               'example_rule': 'median per-trial Staged-T-Linear R2 of the typical unit',
               'palette': {'structures': STRUCT, 'baselines': {k: v[0] for k, v in BASE.items()}, 'phases': RAMP}},
              open(FIG / 'params.json', 'w'), indent=2)
    if 'O1' in want and (C.out_root() / 'po2' / 'traces.csv').exists():
        fig_o1()
    fig_online(want)
    print('typical unit', unit, 'example trial', tid, '->', sorted(p.name for p in FIG.glob('*.png')))


if __name__ == '__main__':
    main()

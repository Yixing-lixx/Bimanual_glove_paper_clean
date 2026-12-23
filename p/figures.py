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
    O1 glove characterisation (PO2.a, CPO2-3), single column: cycles 2-4 of the example sine test of each amplitude,
       command and measured pressure
    O3 online evaluation (PO3, CO9-1c): success rate of the 8 models per task, k/n beside each point, terminated
       models hollow
    O4, O5 online example, BP / BO: (a) 3-4 video frames of one trial cropped to the hands, with the c hand
       (MediaPipe) and the a-wrist patch as the control page drew them; (b) y-hat (left axis) and the command and
       measured pressure (right axis) over the trial, the frame times marked
    O6, O7 the command pressure of the 10 counted trials of each chosen 10 / 10 model (one row each), BP / BO,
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
        O1: <BG_OUT>/po2/traces.csv (scripts/po2_glove_char.py)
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
from p.style import (AXIS, BASE, CAND_LABEL, CAND_ORDER, GRID, INK, INK2, MODELS, PHASE_RAMP, RAMP, STRUCT,  # noqa: E402,F401
                     TEMPO_LABEL, W1, W2, color_of, style, task_label, trial_label, unit_label)

FIG = C.FIGURES


def labelled(d: pd.DataFrame) -> pd.DataFrame:
    """The data with the display names (CT14-3) appended as unit_label and task_label; the internal keys stay."""
    return d.assign(unit_label=d.unit.map(unit_label), task_label=d.task.map(task_label))


def save(fig, name: str, data: pd.DataFrame, folder: Path = None, exact: bool = False):
    """exact: keep the canvas as it is (its size is the printed size); otherwise crop to the drawing."""
    folder = folder or FIG
    folder.mkdir(parents=True, exist_ok=True)
    kw = {} if exact else {'bbox_inches': 'tight'}
    fig.savefig(folder / f'{name}.pdf', **kw)
    fig.savefig(folder / f'{name}.png', **kw)
    data.to_csv(folder / f'{name}_data.csv', index=False)
    plt.close(fig)


def axes_in(fig, left: float, top: float, w: float, h: float, **kw):
    """Axes placed in inches from the left and top edges of the canvas (single-column figures, CT14-6)."""
    W, H = fig.get_size_inches()
    return fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H], **kw)


def typical_unit(units: pd.DataFrame) -> str:
    d = units[(units.model == 'Direct-Linear') & (units.tempo == 'none')].set_index('unit').R2
    return str((d - d.median()).abs().idxmin())


def s8_y(unit: str) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    with np.load(C.out_root() / 's8' / f'{unit}.npz') as z:
        ids = [str(t) for t in z['trial_ids']]
        return ids, [z[f't{i}_none_y'] for i in range(len(ids))], [z[f't{i}_none_mask'] for i in range(len(ids))]


def fig_a(unit: str, folder: Path = None):
    ids, ys, ms = s8_y(unit)
    with np.load(C.out_root() / 's9' / 'targets' / 'aligned' / f'{unit}.npz') as z:
        al = z['aligned'][:, :, list(z['candidates']).index('thumb_fingers')].astype(float)
    yall = np.concatenate([y[m] for y, m in zip(ys, ms)])
    al = al * (yall.std() + 1e-12) + yall.mean()
    fig = plt.figure(figsize=(W1, 5.9))
    ax = [axes_in(fig, 0.48, 0.25, 2.94, 1.2)]
    ax.append(axes_in(fig, 0.48, 2.13, 2.94, 1.2, sharey=ax[0]))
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
    ax[1].set(xlabel='DBA template axis (normalised)', ylabel='y (palm lengths)',
              title='(b) aligned on bimanual relation (DBA)')
    ax[1].legend(loc='upper right', fontsize=8, borderaxespad=0)
    # (c-e) candidates over the 38 units: y highlighted, the others in neutral grey; bar = median
    cand = pd.read_csv(C.out_root() / 's9' / 'targets' / 'units.csv')
    for j, (col, title) in enumerate((('consistency', '(c) consistency C'), ('roughness', '(d) roughness'),
                                      ('R2_ceiling', '(e) noise ceiling\nR²max'))):
        a = axes_in(fig, (0.32, 1.45, 2.66)[j], 4.12, 0.77, 1.0)
        for i, c in enumerate(CAND_ORDER):
            v = cand.loc[cand.candidate == c, col].to_numpy()
            x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(v))
            a.scatter(x, v, s=4, color=STRUCT['Direct'] if c == 'thumb_fingers' else INK2,
                      alpha=0.8 if c == 'thumb_fingers' else 0.45, linewidth=0, zorder=2)
            a.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=INK, lw=1.6, zorder=3)
            rows += [{'panel': col, 'trial_id': u, 'label': unit_label(u), 'x': c, 'y': w}
                     for u, w in zip(cand.loc[cand.candidate == c, 'unit'], v)]
        a.set_xticks(range(len(CAND_ORDER)), [CAND_LABEL[c] for c in CAND_ORDER], rotation=90)
        a.set_title(title)
        a.title.set_x(-0.3)
    save(fig, 'figA_target', pd.DataFrame(rows), folder, exact=True)


def bands(ax, lab: np.ndarray, y0: float, h: float, k: int, seg: str):
    """Colour band of a label sequence of segmentation seg ('rel' / 'T') over normalised time between y0 and y0 + h."""
    T = len(lab)
    edges = np.r_[0, np.flatnonzero(np.diff(lab)) + 1, T]
    for a, b in zip(edges[:-1], edges[1:]):
        ax.add_patch(plt.Rectangle((a / T, y0), (b - a) / T, h, color=phase_color(int(lab[a]), k, seg), lw=0))


def phase_color(j: int, k: int, seg: str) -> str:
    """Colour of phase j (0-based) of k of segmentation seg ('rel' / 'T'): its ramp, light to dark (figures B, F)."""
    return PHASE_RAMP[seg][int(np.round(j * 4 / max(k - 1, 1)))]


def fig_b(unit: str, folder: Path = None):
    with np.load(C.out_root() / 's9' / 'segmentation' / 'labels' / f'{unit}.npz') as z:
        ids, k = [str(t) for t in z['trial_ids']], int(z['k'])
        lab = {t: (z[f'{t}_rel'], z[f'{t}_T'], z[f'{t}_y'], z[f'{t}_mask']) for t in ids}
    yall = np.concatenate([v[2][v[3]] for v in lab.values()])
    lo, hi = np.percentile(yall, [1, 99])
    row_h, top, below = 0.25, 0.27, 1.48                     # in: a trial's row, title, x axis and legend
    fig = plt.figure(figsize=(W1, row_h * len(ids) + top + below))
    ax = axes_in(fig, 0.6, top, 2.6, row_h * len(ids))
    rows = []
    halo = [pe.Stroke(linewidth=1.9, foreground=INK), pe.Normal()]
    for r, tid in enumerate(ids):
        rel, T, y, m = lab[tid]
        y0 = len(ids) - 1 - r
        bands(ax, rel, y0 + 0.49, 0.41, k, 'rel')
        bands(ax, T, y0 + 0.04, 0.41, k, 'T')
        t = (np.arange(len(y)) + 0.5) / len(y)
        ys = y0 + 0.04 + 0.86 * np.clip((y - lo) / (hi - lo), 0, 1)
        ax.plot(t, np.where(m, ys, np.nan), color='white', lw=0.8, path_effects=halo)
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
    sc.set_yticks([n - 1 + 0.04, n - 1 + 0.90], [f'{v:.1f}' for v in (lo, hi)])
    sc.tick_params(axis='y', pad=2)
    phases = {s: tuple(plt.Rectangle((0, 0), 1, 1, color=phase_color(j, k, s), lw=0) for j in range(k))
              for s in ('rel', 'T')}
    line = plt.Line2D([], [], color='white', lw=0.8, path_effects=halo)
    fig.legend([phases['rel'], phases['T'], line],
               [f'rel phases 1–{k} (light → dark), upper band:\nbimanual ordered segmentation',
                f'T phases 1–{k} (light → dark), lower band:\nequal-time split',
                'target y: hand a thumb–four-finger distance in\npalm lengths; scale at right, same in every row;\n'
                'gap = hand a not detected'],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc='lower left', bbox_to_anchor=(0.01, 0.005),
               fontsize=8, handlelength=3.0, borderaxespad=0.2, labelspacing=0.4)
    save(fig, 'figB_segmentation', pd.DataFrame(rows), folder, exact=True)


def fig_c(folder: Path = None):
    seg = pd.read_csv(C.out_root() / 's9' / 'segmentation' / 'units.csv')
    fig = plt.figure(figsize=(W1, 2.75))
    ax = [axes_in(fig, 0.45, 0.4, 0.82, 1.9), axes_in(fig, 1.74, 0.4, 1.7, 1.9)]
    a = ax[0]                                   # AMI(rel, T): one value per unit, deterministic jitter
    jit = np.random.default_rng(0).uniform(-0.15, 0.15, len(seg))
    a.scatter(jit, seg.AMI_rel_T, s=14, color=STRUCT['Staged-rel'], edgecolor='white', linewidth=0.6, zorder=2)
    a.plot([-0.25, 0.25], [seg.AMI_rel_T.median()] * 2, color=INK, lw=2.0, zorder=3)
    a.annotate(f'{seg.AMI_rel_T.median():.2f}', (0.28, seg.AMI_rel_T.median()), va='center', fontsize=8, color=INK)
    a.set_xticks([])
    a.tick_params(axis='x', bottom=False)
    a.spines['bottom'].set_visible(False)       # no x quantity: the points are only spread sideways
    a.set_xlim(-0.32, 0.72)
    a.set_ylim(0, 1)
    a.set_ylabel('AMI(rel, T)')
    a.set_title(f'{len(seg)} units\n(points jittered)')
    a = ax[1]
    q = ('track_T', 'track_rel')
    for _, r in seg.iterrows():
        a.plot([0, 1], [r[q[0]], r[q[1]]], color=AXIS, lw=0.6, zorder=1)
    for x, col, c in ((0, q[0], STRUCT['Staged-T']), (1, q[1], STRUCT['Staged-rel'])):
        a.scatter(np.full(len(seg), x), seg[col], s=14, color=c, edgecolor='white', linewidth=0.6, zorder=2)
        a.plot([x - 0.18, x + 0.18], [seg[col].median()] * 2, color=INK, lw=2.0, zorder=3)
        out = -1 if x == 0 else 1                # medians outside the pair, clear of the lines
        a.annotate(f'{seg[col].median():.2f}', (x + 0.21 * out, seg[col].median()), va='center',
                   ha='right' if x == 0 else 'left', fontsize=8, color=INK)
    better = int((seg[q[1]] > seg[q[0]]).sum())
    a.set_xticks([0, 1], ['Staged-T\n(gate T)', 'Staged-rel\n(gate rel)'])
    a.set_xlim(-0.6, 1.6)
    low = float(seg[list(q)].min().min())
    a.set_ylim(low - 0.13, 1.01)
    a.set_ylabel('online tracking rate')
    a.set_title(f'rel > T in\n{better}/{len(seg)} units')
    a.text(1.58, low - 0.125, 'share of frames where the\nonline phase = offline label;\nline = same unit', ha='right',
           va='bottom', fontsize=7, color=INK2, linespacing=1.1)
    save(fig, 'figC_segmentation_compare', labelled(seg[['unit', 'participant', 'task', 'c_hand', 'k', 'AMI_rel_T',
                                                          'track_rel', 'track_T']]), folder, exact=True)


def fig_d(units: pd.DataFrame, folder: Path = None):
    d = units[units.tempo == 'none']
    pos = [0, 1, 2, 3.5, 4.5, 5.5, 7, 8]
    fig = plt.figure(figsize=(W1, 3.4))
    ax = axes_in(fig, 1.05, 0.25, 1.95, 2.7)                # models down the axis, medians in a column at the right
    rng = np.random.default_rng(0)
    for x, m in zip(pos, MODELS):
        v = d[d.model == m].R2.values
        if not len(v):
            continue
        ax.boxplot(v, positions=[x], widths=0.62, showfliers=False, orientation='horizontal',
                   medianprops={'color': INK, 'lw': 1.5}, boxprops={'color': AXIS}, whiskerprops={'color': AXIS},
                   capprops={'color': AXIS})
        mk = BASE[m][1] if m in BASE else 'o'
        ax.scatter(v, x + rng.uniform(-0.2, 0.2, len(v)), s=9, marker=mk, color=color_of(m), edgecolor='white',
                   linewidth=0.4, zorder=3)
        ax.annotate(f'{np.median(v):.3f}', (1.03, x), va='center', fontsize=8, color=INK, annotation_clip=False,
                    xycoords=('axes fraction', 'data'))
    ax.set_yticks(pos, MODELS, fontsize=8)
    ax.set_ylim(8.6, -0.6)
    ax.annotate('median', (1.03, 1.02), xycoords='axes fraction', va='bottom', fontsize=8, color=INK2,
                annotation_clip=False)
    ax.set_xlabel('R² (original tempo)')
    lo = np.floor(d.R2.min() * 10) / 10
    ax.set_xlim(max(lo, -0.6), 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '0.25', '0.5', '0.75', '1'])
    ax.set_title('38 units, original tempo')
    save(fig, 'figD_main_r2', labelled(d[d.model.isin(MODELS)][['unit', 'participant', 'task', 'c_hand', 'model', 'R2',
                                                                 'RMSE', 'n_frames']]), folder, exact=True)


def fig_e(units: pd.DataFrame, folder: Path = None):
    g = units.groupby(['model', 'tempo']).R2
    s = pd.DataFrame({'median': g.median(), 'q25': g.quantile(0.25), 'q75': g.quantile(0.75)}).reset_index()
    fig = plt.figure(figsize=(W1, 5.3))
    ax = [axes_in(fig, 0.5, 0.25, 2.9, 1.2)]
    ax += [axes_in(fig, 0.5, top, 2.9, 1.2, sharex=ax[0], sharey=ax[0]) for top in (1.75, 3.25)]
    x = np.arange(len(EV.TEMPOS))
    groups = (('Linear', MODELS[0:3]), ('GMR', MODELS[3:6]), ('Baselines', MODELS[6:8]))
    for a, (name, ms) in zip(ax, groups):
        for j, m in enumerate(ms):
            r = s[s.model == m].set_index('tempo').reindex(list(EV.TEMPOS))
            if r['median'].isna().all():
                continue
            off = (j - (len(ms) - 1) / 2) * 0.08
            mk, ls = BASE[m][1:] if m in BASE else ('o', '-')
            a.errorbar(x + off, r['median'], yerr=[r['median'] - r.q25, r.q75 - r['median']], color=color_of(m),
                       marker=mk, ms=4, lw=1.4, ls=ls, elinewidth=0.8, capsize=0, label=m)
        a.set_xticks(x, [TEMPO_LABEL[t].replace(' ', '\n', 1) for t in EV.TEMPOS], fontsize=8)
        a.set_title(name)
        a.set_ylabel('R² (median, IQR)')
        a.tick_params(labelbottom=a is ax[-1])
    handles = ([plt.Line2D([], [], color=c, marker='o', ms=4, lw=1.4) for c in STRUCT.values()]
               + [plt.Line2D([], [], color=c, marker=mk, ms=4, lw=1.4, ls=ls) for c, mk, ls in BASE.values()])
    names = list(STRUCT) + list(BASE)
    for part, y in ((slice(0, 3), 0.04), (slice(3, 5), 0.0)):
        fig.legend(handles[part], names[part], loc='lower center', ncol=3, bbox_to_anchor=(0.53, y), fontsize=8,
                   borderaxespad=0.2)
    save(fig, 'figE_tempo', s[s.model.isin(MODELS)], folder, exact=True)


def example_trial(unit: str) -> str:
    """Example trial of figure F: the unit's trial with the median per-trial Staged-T-Linear R2."""
    z = np.load(C.out_root() / 's7' / 'pred' / f'{unit}.npz')
    ids = [str(t) for t in z['trial_ids']]
    r2 = []
    for t in ids:
        m = z[f'{t}_none_mask']
        r2.append(EV.r2_rmse(z[f'{t}_none_y'][m], z[f'{t}_none_pred_Staged-T-Linear'][m])[0])
    return ids[int(np.argsort(r2)[len(r2) // 2])]


def fig_f(units: pd.DataFrame, unit: str, folder: Path = None) -> str:
    z = np.load(C.out_root() / 's7' / 'pred' / f'{unit}.npz')
    ids = [str(t) for t in z['trial_ids']]
    tid = example_trial(unit)
    show = ['Direct-Linear', 'Staged-T-Linear', 'Staged-rel-Linear', 'Direct-LSTM']
    gates = (('T', 'Staged-T gate'), ('rel', 'Staged-rel gate'))
    fig = plt.figure(figsize=(W1, 5.12))
    ax = np.empty((3, 2), dtype=object)
    for c, left in enumerate((0.46, 2.02)):
        for r_, (top, h) in enumerate(((0.25, 1.65), (2.02, 0.62), (2.74, 0.62))):
            ax[r_, c] = axes_in(fig, left, top, 1.42, h, sharex=ax[0, c] if r_ else None,
                                sharey=ax[r_, 0] if c else None)
            ax[r_, c].tick_params(labelbottom=r_ == 2, labelleft=c == 0)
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
            ls = BASE[name][2] if name in BASE else '-'
            a.plot(t, p, color=color_of(name), lw=1.2, ls=ls, label=f'ŷ {name}')
            rows += [{'tempo': w, 'series': name, 't_s': a_, 'value': float(b)} for a_, b in zip(t, p)]
        rows += [{'tempo': w, 'series': 'y', 't_s': a_, 'value': float(b), 'scored': bool(s_)}
                 for a_, b, s_ in zip(t, y, m)]
        a.set_title(f'(a) {trial_label(tid)}, original' if c == 0 else f'(b) same, {TEMPO_LABEL[w].lower()}')
        for r_, (p, name) in zip((1, 2), gates):
            g = z[f'{key}_gamma_{p}'].astype(float)
            k = g.shape[1]
            ax[r_, c].stackplot(t, g.T, colors=[phase_color(j, k, p) for j in range(k)], lw=0)
            ax[r_, c].set_ylim(0, 1.42)                    # the stack fills 0-1; the white band above holds the name
            ax[r_, c].set_yticks([0, 1])
            ax[r_, c].spines['left'].set_bounds(0, 1)
            ax[r_, c].grid(False)
            ax[r_, c].text(0.0, 1.0, name, transform=ax[r_, c].transAxes, ha='left', va='top', fontsize=8,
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
    ax[0, 0].yaxis.set_label_coords(-0.23, 0.5)
    ax[1, 0].yaxis.set_label_coords(-0.23, -0.08)           # middle of the two rows
    h, l_ = ax[0, 0].get_legend_handles_labels()
    H = fig.get_figheight()
    kw = {'loc': 'upper center', 'fontsize': 8, 'borderaxespad': 0, 'handletextpad': 0.5}
    fig.legend(h, l_, ncol=2, bbox_to_anchor=(0.5, 1 - 3.82 / H), handlelength=2.2, columnspacing=1.5, **kw)
    # phase legend, one row per segmentation (the legend fills column by column)
    phases = [plt.Rectangle((0, 0), 1, 1, color=phase_color(j, k, p), lw=0) for j in range(k) for p, _ in gates]
    fig.legend(phases, [f'{p} phase {j + 1}' for j in range(k) for p, _ in gates], ncol=k,
               bbox_to_anchor=(0.5, 1 - 4.4 / H), handlelength=1.0, columnspacing=0.8,
               title='γ rows, stacked: probability of each phase\nfrom the online HMM (sums to 1)', title_fontsize=8, **kw)
    save(fig, 'figF_example', pd.DataFrame(rows), folder, exact=True)
    return tid


ONLINE = ('O1', 'O3', 'O4', 'O5', 'O6', 'O7')
FIGS = ('A', 'B', 'C', 'D', 'E', 'F') + ONLINE
AMP_COLOR = {100.0: RAMP[4], 50.0: RAMP[1]}         # O1: amplitude is ordinal, the blue ramp (dark = higher)


def amp_color(hi: float) -> str:
    return AMP_COLOR.get(float(hi), RAMP[2])


def fig_o1():
    """Glove characterisation (PO2.a, CPO2-3): a few cycles of the sine test of each amplitude, single column; values
    from scripts/po2_glove_char.py."""
    tr = pd.read_csv(C.out_root() / 'po2' / 'traces.csv')
    amps = [a for a in sorted(tr.hi_kpa.unique(), reverse=True) if a in AMP_COLOR]
    tr = tr[tr.hi_kpa.isin(amps)]
    fig, ax = plt.subplots(figsize=(W1, 2.15))
    dash = (0, (4, 2))
    for hi in amps:
        c = tr[(tr.hi_kpa == hi) & (tr.signal == 'command')]
        m = tr[(tr.hi_kpa == hi) & (tr.signal == 'measured')]
        ax.plot(c.t_s, c.kpa, color=INK2, lw=0.9, ls=dash, zorder=2)
        ax.plot(m.t_s, m.kpa, color=amp_color(hi), lw=1.4, zorder=3, label=f'measured, 0–{hi:g} kPa')
    ax.plot([], [], color=INK2, lw=0.9, ls=dash, label='command')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('pressure (kPa)')
    ax.set_title('Sine command, period 4 s')
    t0, t1 = round(tr.t_s.min()), round(tr.t_s.max())
    ax.set_xlim(t0, t1)
    ax.set_xticks(range(t0, t1 + 1, 2))
    ax.set_ylim(0, 165)                                      # room for the two-row legend above the peaks
    ax.set_yticks(range(0, 121, 20))
    ax.legend(loc='upper center', ncol=2, columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout()
    save(fig, 'figO1_glove_sine', tr)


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
    """Success rates of the 8 models per task (formal sessions), labelled in per cent (CPO3-1h; the counts are in
    Table O3); values from scripts/po3_eval.py."""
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
            txt = f'{100 * v.rate:.0f} %' + (' (terminated)' if v.terminated else '')
            ax.annotate(txt, (v.rate, yi), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7,
                        color=INK)
        ax.set_xlim(-0.02, 1.38)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '0.25', '0.5', '0.75', '1'])
        ax.set_xlabel('success rate (successes / n)')
        ax.set_title(f'({"ab"[task == "cs"]}) {task_label(task)}: success = {SUCCESS_DEF[task]}', fontsize=8)
        ax.grid(axis='y', visible=False)
        ax.axhline(4.5, color=GRID, lw=0.8)
        ax.axhline(1.5, color=GRID, lw=0.8)
    axes[0].set_yticks(y, MODELS)
    axes[0].set_ylim(-0.6, len(MODELS) - 0.4)
    handles = [plt.Line2D([], [], ls='', marker='o', ms=6, mfc=INK2, mec=INK2),
               plt.Line2D([], [], ls='', marker='o', ms=6, mfc='white', mec=INK2, mew=1.3)]
    fig.legend(handles, ['all trials done', 'terminated: no success in the first trials'],
               loc='lower center', ncol=2, fontsize=8, bbox_to_anchor=(0.55, -0.075))
    fig.text(0.55, -0.12, 'n = counted pressurised trials (marked success or failure; void trials not counted): '
                          'at most 10 per model, 5 if terminated. Participant p2.', ha='center', fontsize=7, color=INK2)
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


def fig_online_example(task: str, folder: Path = None):
    """Figure O4 (BP) / O5 (BO): video frames of one trial with the overlay, then y-hat and pressure over time."""
    import matplotlib.image as mpimg
    par = po3_params()['example'][task]
    fr = pd.read_csv(PO3 / f'example_{task}_frames.csv')
    ov = pd.read_csv(PO3 / f'example_{task}_overlay.csv')
    tr = pd.read_csv(PO3 / f'example_{task}_trace.csv')
    n = len(fr)
    w, h = fr.x1[0] - fr.x0[0], fr.y1[0] - fr.y0[0]
    # layout in inches (CPO3-1c): the frames span the whole width, the plot keeps room for its two y labels; mid holds
    # the circled numbers and the one-line title of (b). Text 11-12 pt: the figure is shrunk in the paper (CPO3-1f)
    gap, plot_h, bottom, mid, top = 0.05, 1.6, 1.07, 0.47, 0.5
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
        ax.set_title(f'{circled(r.k)}  {r.t_frame_s:.2f} s', loc='left', fontsize=11, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if k == 0:
            ax.annotate('(a) Video frames, cropped to the hands',
                        (0, 1), xycoords='axes fraction', xytext=(0, 19), textcoords='offset points', fontsize=12,
                        va='bottom')
    leg = [plt.Line2D([], [], color=HAND_COLOR['c'], lw=1.2, marker='.', ms=3, label='c hand (MediaPipe)'),
           plt.Line2D([], [], ls='', marker='o', ms=6, mfc='none', mec=HAND_COLOR['patch'], mew=1.4,
                      label='a wrist (colour patch)')]
    if (ov.part == 'a').any():
        leg.insert(1, plt.Line2D([], [], color=HAND_COLOR['a'], lw=1.2, label='a hand (MediaPipe, when found)'))
    ax = fig.add_axes([0.98 / W2, bottom / H, (W2 - 1.6) / W2, plot_h / H])
    y = tr[tr.signal == 'y_hat']
    col = color_of(par['model'])
    ax.plot(y.t_s, y.value, color=col, lw=1.3, label=f"ŷ, {par['model']}")
    ax.set_ylabel('ŷ, a-hand opening\n(palm lengths, axis\ninverted: up = closed)', fontsize=11)
    ax.set_xlabel('time from the go (s)', fontsize=12)
    ax2 = ax.twinx()
    c = tr[tr.signal == 'p_cmd']
    m = tr[tr.signal == 'p_meas']
    ax2.plot(c.t_s, c.value, color=P_CMD_COLOR, lw=1.1, label='command')
    ax2.step(m.t_s, m.value, where='post', color=P_MEAS_COLOR, lw=1.0, label='measured (ADC, last reply held)')
    p_max = par['p_max_kpa']
    ax2.axhline(0.5 * p_max, color=AXIS, lw=0.8, ls=(0, (2, 2)), label=f'50 % of p_max = {0.5 * p_max:g} kPa')
    ax2.set_ylabel('pressure (kPa)', fontsize=12)
    for a in (ax, ax2):
        a.tick_params(labelsize=11)
    ax2.spines['right'].set_visible(True)
    ax2.grid(False)
    top = np.nanmax([m.value.max(), c.value.max()])
    ax2.set_ylim(0, top * 1.22)
    yl = ax.get_ylim()
    ax.set_ylim(yl[1], yl[0] - (yl[1] - yl[0]) * 0.22)       # inverted: up = closed, as the pressure (CPO3-1c)
    t_end = max(y.t_s.max(), c.t_s.max())
    ts = fr.t_frame_s.values
    near = np.diff(ts) < 0.03 * t_end                    # labels of frames this close are pushed apart
    shift = np.zeros(len(ts))
    shift[1:][near] += 5
    shift[:-1][near] -= 5
    for (_, r), dx in zip(fr.iterrows(), shift):
        ax.axvline(r.t_frame_s, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.annotate(circled(r.k), (r.t_frame_s, 1.0), xycoords=('data', 'axes fraction'), xytext=(dx, 2),
                    textcoords='offset points', ha='center', va='bottom', fontsize=12, color=INK)
    ax.set_xlim(0, t_end)
    ax.set_title(f"(b) {task_label(task)}, {par['model']}, one successful trial ({par['duration_s']:.1f} s)",
                 fontsize=12, loc='left', pad=18)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2 + leg, l1 + l2 + [x.get_label() for x in leg], loc='lower center', ncol=3, fontsize=11,
               bbox_to_anchor=(0.5, 0.0), borderaxespad=0.2, handlelength=1.8, columnspacing=1.2, labelspacing=0.3)
    name = {'bp': 'figO4_online_example_bp', 'cs': 'figO5_online_example_bo'}[task]
    data = pd.concat([tr.assign(part='trace'), fr.assign(part='frame'), ov.rename(columns={'part': 'overlay'})
                      .assign(part='overlay')], ignore_index=True).assign(task=task, task_label=task_label(task),
                                                                          session=par['session'], trial=par['trial'])
    save(fig, name, data, folder, exact=True)
    return name


def commands_panel(ax, cm: pd.DataFrame, md: pd.DataFrame, model: str, align: str, p_max: float, task: str,
                   tag: str = None):
    """One model's trials and median. With tag (the paper figure): one-line title, no legend or x label of its own."""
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
    ax.set_ylabel('command pressure (kPa)')
    ax.set_ylim(0, p_max * 1.08)
    if tag is not None:
        ax.set_xlabel('')
        ax.set_title(f'{tag}{task_label(task)}, {model}, {k} / {n} successful', loc='left')
        return
    ax.set_title(f'{task_label(task)}, {model}: n = {n} trials, {k} successful\n{how}; p_max {p_max:g} kPa',
                 fontsize=7, loc='left')
    ax.plot([], [], color=col, lw=0.6, alpha=0.7, label='one trial')
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(x) for x in ('one trial', 'median over trials', f'50 % of p_max = {0.5 * p_max:g} kPa')]
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc='upper center', bbox_to_anchor=(0.5, -0.3),
              ncol=3, fontsize=6.5)


def fig_commands(task: str, draft: bool):
    """Figure O6 (BP) / O7 (BO): the command pressure of the counted trials of each chosen 10 / 10 model, overlaid;
    single column, one row per model, one legend (CPO3-1e)."""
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
    n = len(models)
    fig, axes = plt.subplots(n, 1, figsize=(W1, 1.75 * n + 0.45), squeeze=False, sharex=True, sharey=True)
    for i, model in enumerate(models):
        commands_panel(axes[i, 0], cm, md, model, par['align'], p_max, task, f'({"abcd"[i]}) ' if n > 1 else '')
    axes[-1, 0].set_xlabel('time / trial duration (go to stop)' if par['align'] == 'norm'
                           else 'time from the start of closing (s)')
    fig.tight_layout(h_pad=0.8)
    trial = tuple(plt.Line2D([], [], color=color_of(m), lw=1.0, alpha=0.7) for m in models)
    med = plt.Line2D([], [], color=INK, lw=1.8)
    half = plt.Line2D([], [], color=AXIS, lw=0.8, ls=(0, (2, 2)))
    fig.legend([trial, med, half], ['one trial', 'median over trials', f'50 % of p_max = {0.5 * p_max:g} kPa'],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 0.01), handlelength=1.8, columnspacing=1.0, handletextpad=0.5)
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
            out.append(('drafts/' if draft else '') + fig_online_example(task, DRAFTS if draft else None))
    for f, task in (('O6', 'bp'), ('O7', 'cs')):
        if f in want and par['commands'][task]['models']:
            out.append(('drafts/' if draft else '') + fig_commands(task, draft))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('figs', nargs='*', choices=list(FIGS), help='only these figures (default: all)')
    ap.add_argument('--draft', action='store_true',
                    help='figures A-F, O4, O5 into p/figures/drafts/ (not committed); nothing else is written')
    a = ap.parse_args()
    style()
    want = set(a.figs or FIGS)
    if a.draft:
        want = set(a.figs or 'ABCDEF')
        if want - {*'ABCDEF', 'O4', 'O5'}:
            ap.error('--draft: only figures A-F, O4, O5')
        for f, task in (('O4', 'bp'), ('O5', 'cs')):
            if f in want:
                fig_online_example(task, FIG / 'drafts')
        want -= {'O4', 'O5'}
        if not want:
            print('drafts ->', FIG / 'drafts')
            return
    if want <= set(ONLINE):
        if 'O1' in want:
            fig_o1()
        print('->', sorted(p.name for p in FIG.glob('figO1*') if 'O1' in want), fig_online(want))
        return
    units = pd.read_csv(C.out_root() / 's7' / 'units.csv')
    unit = typical_unit(units)
    to = FIG / 'drafts' if a.draft else None
    draw = {'A': lambda: fig_a(unit, to), 'B': lambda: fig_b(unit, to), 'C': lambda: fig_c(to),
            'D': lambda: fig_d(units, to), 'E': lambda: fig_e(units, to)}
    for f in 'ABCDE':
        if f in want:
            draw[f]()
    tid = fig_f(units, unit, to) if 'F' in want else None
    if a.draft:
        print('drafts ->', to)
        return
    if tid is None:                                          # the example trial of params.json without drawing F
        tid = example_trial(unit)
    json.dump({'typical_unit': unit, 'typical_unit_label': unit_label(unit),
               'rule': 'Direct-Linear original-tempo R2 closest to the 38-unit median',
               'example_trial': tid, 'example_trial_label': trial_label(tid),
               'example_rule': 'median per-trial Staged-T-Linear R2 of the typical unit',
               'palette': {'structures': STRUCT, 'baselines': {k: v[0] for k, v in BASE.items()}, 'phases': PHASE_RAMP}},
              open(FIG / 'params.json', 'w'), indent=2)
    if 'O1' in want and (C.out_root() / 'po2' / 'traces.csv').exists():
        fig_o1()
    fig_online(want)
    print('typical unit', unit, 'example trial', tid, '->', sorted(p.name for p in FIG.glob('*.png')))


if __name__ == '__main__':
    main()

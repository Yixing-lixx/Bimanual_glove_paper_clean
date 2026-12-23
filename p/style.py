"""Global style of the paper figures and tables (p/README.md section 1; decision CT14-2): palette, fonts, sizes,
export settings, model and tempo order, display names of the tasks, units and trials (BP / BO, 'P3-BP-cL'; CT14-3).
Only presentation; no analysis.

Colours: the reference categorical palette of the dataviz guide (slots 1-3, validated all-pairs there): Direct blue,
Staged-T orange, Staged-rel aqua; baselines in neutral greys with distinct markers; phases of rel
and T with one ordinal ramp each, light to dark (CT14-5b): rel the blue ramp (steps 250-650), T an orange ramp (hue of
Staged-T, 5 steps of equal OKLCH lightness distance, 0.76 to 0.42). The blue ramp also serves other ordinal values
(amplitude in figure O1).
"""

import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
STRUCT = {'Direct': '#257de0', 'Staged-T': '#f47230', 'Staged-rel': '#00b894'}
# baselines: colour, marker, line style (both square; told apart by grey level and line style, CT14-7)
BASE = {'Direct-GB': ('#666666', 's', '-'), 'Direct-LSTM': ('#9c9c9c', 's', '--')}
RAMP = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0f4a96']
RAMP_T = ['#ff8f5b', '#ec6b27', '#cb5201', '#a54102', '#803100']
PHASE_RAMP = {'rel': RAMP, 'T': RAMP_T}
MODELS = ['Direct-Linear', 'Staged-T-Linear', 'Staged-rel-Linear', 'Direct-GMR', 'Staged-T-GMR', 'Staged-rel-GMR',
          'Direct-GB', 'Direct-LSTM']
TEMPO_LABEL = {'none': 'Original', 'global': 'Global ×1.5', 'local': 'Local ×2.5', 'pause': 'Pause 0.7 s'}
W1, W2 = 3.5, 7.16                                   # IEEE single and double column widths (in)
CAND_ORDER = ['thumb_fingers', 'four_finger', 'total_bend', 'thumb_index', 'opening']      # as table 2 (CT11-2)
CAND_LABEL = {'thumb_fingers': 'y', 'four_finger': 'four-finger flex.', 'total_bend': 'total bend',
              'thumb_index': 'thumb–index', 'opening': 'openness'}
TASK_LABEL = {'bp': 'BP', 'cs': 'BO'}                # display names (CT14-3): bottle passing, bottle opening


def task_label(task: str) -> str:
    return TASK_LABEL[task]


def group_label(participant: str, task: str) -> str:
    """'p3', 'bp' -> 'P3-BP'."""
    return f'{participant.upper()}-{task_label(task)}'


def unit_label(unit: str) -> str:
    """Unit 'p3_bp_cL' -> 'P3-BP-cL' (CT14-3; the repository keeps 'p3_bp_cL')."""
    p, task, c = unit.split('_')
    return f'{group_label(p, task)}-{c}'


def trial_label(trial_id: str) -> str:
    """Trial 'p3_bp_01' -> 'P3-BP-01'."""
    p, task, n = trial_id.split('_')
    return f'{group_label(p, task)}-{n}'


def style():
    plt.rcParams.update({
        'font.family': ['Segoe UI', 'DejaVu Sans'], 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.edgecolor': AXIS,
        'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.grid': True,
        'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.axisbelow': True, 'axes.spines.top': False,
        'axes.spines.right': False, 'lines.linewidth': 1.2, 'pdf.fonttype': 42, 'savefig.dpi': 300,
        'legend.frameon': False, 'axes.titlelocation': 'left'})


def color_of(model: str) -> str:
    return BASE[model][0] if model in BASE else STRUCT[model.rsplit('-', 1)[0]]

"""Constants of the glove console and the policies it runs (decision CO1-1).

The console drives one outlet of the 32-regulator station (github.com/kyrixn/giga-regulator-control, firmware in
voltage mode): a command is `valve,mV`, and the regulator's output is kPa = mV x 0.06 - 100.

The policies are this repository's (bgclean.policy): {Direct, Staged-T, Staged-rel} x {Linear, GMR} and Direct-GB
(CT9-2, CT9-3, CT6-1, CT6-2), and Direct-LSTM (bgclean.sequence, CT10-1; online since O7, CO9-1c); target y =
thumb-to-fingers distance of the assisted (a) hand / palm size (CT11-1a).
Left / right are the participant's anatomical left / right everywhere (CT2-1b): landmark slot 0 = left hand,
slot 1 = right hand, as in S1.
"""

import os
from pathlib import Path

from bgclean import config as BC
from bgclean.landmarks import MODEL_SHA256  # noqa: F401  (checked when the detector model is loaded)
from bgclean.policy import MODELS

ROOT = BC.REPO
PKG = Path(__file__).resolve().parent
SESSIONS = Path(os.environ.get('GLOVE_SESSIONS') or ROOT / 'glove_sessions')   # recordings (tests point it elsewhere)
COLOURS = SESSIONS / 'colours_last.json'       # last colour set of the wrist patches (glove_console/wrist.py)
STATIC = PKG / 'static'
DETECTOR_MODEL = ROOT / 'data' / 'hand_landmarker.task'   # the S1 model (data/README.md), sha256 checked
DEPLOY = BC.out_root() / 'deploy'              # p1-p10 deployment bundles (glove_console/deploy.py, O5; not committed)
PAPER_S7 = BC.out_root() / 's7'                # offline leave-one-trial-out results (units.csv, pred/)

FPS = BC.FPS
TASKS = BC.TASKS
PEOPLE = BC.PARTICIPANTS
LSTM = 'Direct-LSTM'
LEARNED = list(MODELS) + [LSTM]                # the eight policies: bgclean.policy.MODELS, then Direct-LSTM
LSTM_STATES = BC.out_root() / 's7' / 'lstm_states'   # T10's weights (scripts/s7_lstm.py --states; not committed)
LSTM_PRETRAINED = 'p2'                         # whose T10 pretraining a session model starts from: the online
                                               # evaluation's participant (CO9-1c); p1-p10 bundles use their own
METHODS = LEARNED + ['Record only']
DEFAULT_METHOD = 'Staged-T-Linear'             # before a model with leave-one-out results is loaded
MIN_TRIALS = 5                                 # recorded trials needed to train a model (deploy.train)
MAX_TRIALS = 15                                # at most this many training trials, as S2 (CT4-1b)

# station
OUTLET = 28
BAUD = 115200
HARD_MAX_KPA = 200.0                           # = 5000 mV, the limit of the station's own scripts
ADC_HZ = 20.0                                  # polling of the measured pressure ('a')
ADC_TEST_HZ = 50.0                             # during a glove test (O13, CO13-1; settable on the page)
ADC_TEST_MAX_HZ = 100.0                        # upper bound of that setting; the replies set the rate reached
OUTPUT_HZ = 50.0                               # output stage
TEST_PAUSE_S = 2.0                             # glove test with several periods: vented this long in between
TEST_MIN_PERIOD_S = 0.2                        # shortest period of a glove test waveform


def kpa_to_mv(kpa):
    return int(round((kpa + 100.0) / 0.06))


def mv_to_kpa(mv):
    return mv * 0.06 - 100.0


def c_slot(a_hand):
    """Slot of the contralateral hand for an assisted hand 'L' / 'R' (anatomical; slot 0 = left hand)."""
    return 1 if a_hand == 'L' else 0


def a_hand_of(c):
    """Assisted hand 'L' / 'R' for the slot c of the contralateral hand."""
    return 'R' if c == 0 else 'L'


def unit_name(source, task, c):
    """Unit / bundle key as in S2: <source>_<task>_cL (c = left hand, slot 0) or _cR."""
    return f"{source}_{task}_c{'L' if c == 0 else 'R'}"


def methods_of(bundle):
    """The models a bundle can run: the seven, and Direct-LSTM if it has one."""
    return [m for m in LEARNED if m != LSTM or (bundle or {}).get('lstm')]

"""Loaders of the per-step outputs (out/s2 units, out/s3 per-trial preprocessing, out/s5 feature parts)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .features import PART_KEYS


def units() -> pd.DataFrame:
    """38 units (out/s2/units.csv): unit, participant, task, c_hand, a_hand, c_slot, a_slot, n_trials, trials."""
    return pd.read_csv(C.out_root() / 's2' / 'units.csv')


def unit_row(unit: str) -> dict:
    u = units()
    return u[u.unit == unit].iloc[0].to_dict()


def trial_ids(row: dict) -> list[str]:
    return row['trials'].split(';')


def parts(trial_id: str, c: int) -> dict:
    """s-independent feature parts of one trial with c = slot of the contralateral hand (out/s5)."""
    with np.load(C.out_root() / 's5' / f'{trial_id}.npz') as z:
        return {k: z[f'c{c}_{k}'] for k in PART_KEYS}


def s3(trial_id: str, keys=('pix', 'det', 'y', 'width', 'height')) -> dict:
    with np.load(C.out_root() / 's3' / f'{trial_id}.npz') as z:
        return {k: z[k] for k in keys}

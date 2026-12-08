"""S8: evaluation protocol and tempo perturbations (method sections 5.1, 5.2, 5.6).

Leave one trial out within each unit. Scoring mask m(t) = 1 where the assisted hand is detected (after a
perturbation: W[d_a](t) > 1 - 1e-9, i.e. both source frames detected). Per unit, model and tempo the scored frames
of all held-out trials are pooled into one R2 and one RMSE.

Tempo perturbations of a test trial (models are not refitted): a source sequence sigma gives, for every perturbed
frame m, the (fractional) original frame sigma_m; any per-frame series is linearly interpolated (W). The raw pixel
keypoints and both detection indicators are warped, frames whose warped detection is below 1 are set missing, and
the causal preprocessing and features are redone; the offline target y is warped with the same sigma.
    original  sigma_m = m
    global    M = round(1.5 T), sigma = linspace(0, T - 1, M)
    local     w = floor(0.25 T), start a uniform in {floor(0.15 T), ..., floor(0.85 T) - w - 1}, the window
              [a, a + w) is stretched to round(2.5 w) frames
    pause     p uniform in {floor(0.3 T), ..., floor(0.7 T) - 1}, frame p is held for 21 extra frames (0.7 s)
Random numbers: one generator per unit, seed crc32('<p>|<task>|<cL or cR>') mod 2^31, drawn in trial order and,
within a trial, in the order global, local, pause. Copied in function from the old repository (a7bbdc8:
Multifeature/time_warp_test.py warp_map / apply_warp, analysis/paper_data.py warp_trial / build_group).
"""

from __future__ import annotations

import zlib

import numpy as np

from . import features as F
from . import preprocess as PP

TEMPOS = ('none', 'global', 'local', 'pause')
PAUSE_FRAMES = int(0.7 * PP.FPS)          # 21


def unit_seed(participant: str, task: str, c_hand: str) -> int:
    """crc32('<p>|<task>|c<L/R>') mod 2^31 (the old repository used '<p>|<task>|<old slot 0/1>')."""
    return zlib.crc32(f'{participant}|{task}|c{c_hand}'.encode()) % 2 ** 31


def warp_map(T: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Source positions sigma (float, original frame index) of every perturbed frame."""
    if kind == 'none':
        return np.arange(T, dtype=float)
    if kind == 'global':
        return np.linspace(0, T - 1, int(round(T * 1.5)))
    if kind == 'local':
        w = int(0.25 * T)
        a = int(rng.integers(int(0.15 * T), int(0.85 * T) - w))
        mid = np.linspace(a, a + w, int(round(w * 2.5)), endpoint=False)
        return np.r_[np.arange(a, dtype=float), mid, np.arange(a + w, T, dtype=float)]
    if kind == 'pause':
        p = int(rng.integers(int(0.3 * T), int(0.7 * T)))
        return np.r_[np.arange(p + 1, dtype=float), np.full(PAUSE_FRAMES, float(p)), np.arange(p + 1, T, dtype=float)]
    raise ValueError(kind)


def apply_warp(arr: np.ndarray, src: np.ndarray) -> np.ndarray:
    """W[x](m) = (1 - lambda) x(floor(sigma_m)) + lambda x(min(floor(sigma_m) + 1, T - 1))."""
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, len(arr) - 1)
    f = (src - lo)[:, None]
    a = arr.reshape(len(arr), -1).astype(np.float64)
    return ((1 - f) * a[lo] + f * a[hi]).reshape((len(src),) + arr.shape[1:])


def unit_warp_maps(participant: str, task: str, c_hand: str, lengths: list[int]) -> list[dict]:
    """sigma of every tempo for every trial of a unit (trials in the unit's order)."""
    rng = np.random.default_rng(unit_seed(participant, task, c_hand))
    return [{w: warp_map(T, w, rng) for w in TEMPOS} for T in lengths]


def warp_trial(pix: np.ndarray, det: np.ndarray, y: np.ndarray, src: np.ndarray) -> tuple:
    """Warped causal keypoints (T', 2, 21, 3), warped detection (T', 2) and warped target (T',) of one trial."""
    wdet = apply_warp(det.astype(np.float64), src) > 1 - 1e-9
    wpix = apply_warp(pix, src)
    wpix[~wdet] = 0.0
    return PP.causal_preprocess(wpix, wdet), wdet, apply_warp(y[:, None], src)[:, 0]


def tempo_versions(pix: np.ndarray, det: np.ndarray, y_a: np.ndarray, c: int, width: int, maps: dict,
                   parts_none: dict | None = None) -> dict:
    """For each tempo: s-independent feature parts (c = slot of the contralateral hand), target y and scoring mask
    (assisted hand = 1 - c detected)."""
    out = {}
    for w, src in maps.items():
        if w == 'none':
            P = PP.causal_preprocess(pix, det)
            out[w] = {'parts': parts_none if parts_none is not None else F.trial_parts(P, c, width),
                      'y': y_a.copy(), 'mask': det[:, 1 - c].copy(), 'src': src}
        else:
            P, wdet, yw = warp_trial(pix, det, y_a, src)
            out[w] = {'parts': F.trial_parts(P, c, width), 'y': yw, 'mask': wdet[:, 1 - c].copy(), 'src': src}
    return out


def r2_rmse(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float]:
    """Pooled R2 (mean of y over the pooled frames) and RMSE."""
    r = y - yhat
    return float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()), float(np.sqrt((r ** 2).mean()))

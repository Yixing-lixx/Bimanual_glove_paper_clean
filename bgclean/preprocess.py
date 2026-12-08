"""S3 / S4 signal processing (method sections 2.1, 2.2, 2.6).

Run-time inputs use the causal path (only the current and past frames):
    fill (last valid frame; frames before the first detection take that frame) -> trailing Hampel (past 14 frames
    + current) -> EMA alpha 0.5                                                            = causal_preprocess
    derivative: causal Savitzky-Golay (4 frames, order 2, value at the newest sample), backward difference x 30
    causal EMA with time constant tau (seconds)
The target uses the offline (zero-phase) path:
    linear interpolation of undetected frames -> centred Hampel (+-7 frames) -> forward-backward EMA 0.5
                                                                                           = offline_keypoints
Arrays are (T, ...) with time on axis 0. Copied in function from the old repository (a7bbdc8:
requests/R02/r02_features.py and analysis/paper_data.py), not imported.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FPS = 30.0
EPS = 1e-8
HAMPEL_TRAIL = 14          # past frames in the trailing Hampel window (plus the current frame)
HAMPEL_HALF = 7            # half width of the centred Hampel window
HAMPEL_NSIG = 3.0
EMA_ALPHA = 0.5
SG_WINDOW, SG_ORDER = 4, 2


# ---------------------------------------------------------------------------
# raw landmarks
# ---------------------------------------------------------------------------

def to_pixels(raw: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalised landmarks (x, y, z) -> pixels (x W, y H, z W), float64; undetected hands stay 0 (2.1)."""
    return raw.astype(np.float64) * np.array([width, height, width], np.float64)


def detection(raw: np.ndarray) -> np.ndarray:
    """(T, 2) bool: the hand has non-zero coordinates in this frame (d^X(t))."""
    return np.abs(raw).reshape(len(raw), 2, -1).sum(-1) > 0


# ---------------------------------------------------------------------------
# causal path (2.2)
# ---------------------------------------------------------------------------

def causal_fill(pix: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Hold the last detected frame per hand; frames before the first detection take that frame (the only place
    where a future frame is used). A hand never detected stays 0."""
    x = pix.astype(np.float64).copy()
    for h in range(x.shape[1]):
        present = det[:, h]
        if not present.any():
            continue
        first = int(np.argmax(present))
        x[:first, h] = x[first, h]
        for t in range(first + 1, len(x)):
            if not present[t]:
                x[t, h] = x[t - 1, h]
    return x


def causal_hampel(x: np.ndarray, window: int = HAMPEL_TRAIL, n_sig: float = HAMPEL_NSIG) -> np.ndarray:
    """Trailing Hampel on every coordinate: window = past `window` frames + current, padded with the first frame."""
    T = len(x)
    flat = x.reshape(T, -1)
    pad = np.vstack([np.repeat(flat[:1], window, 0), flat])
    win = sliding_window_view(pad, window + 1, axis=0)[:T]           # (T, D, window + 1)
    med = np.median(win, axis=-1)
    mad = 1.4826 * np.median(np.abs(win - med[..., None]), axis=-1)
    out = flat.copy()
    bad = (mad > 0) & (np.abs(flat - med) > n_sig * mad)
    out[bad] = med[bad]
    return out.reshape(x.shape)


def causal_ema(x: np.ndarray, alpha: float = EMA_ALPHA) -> np.ndarray:
    """y(t) = alpha x(t) + (1 - alpha) y(t - 1), y(0) = x(0)."""
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = alpha * x[t] + (1 - alpha) * out[t - 1]
    return out


def causal_preprocess(pix: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Causal keypoints p(t): fill -> trailing Hampel -> EMA 0.5."""
    return causal_ema(causal_hampel(causal_fill(pix, det)))


def sg_coeffs(window: int = SG_WINDOW, order: int = SG_ORDER) -> np.ndarray:
    """Causal Savitzky-Golay weights for [x(t - window + 1), ..., x(t)], value at the newest sample.
    For (4, 2): [0.05, -0.15, 0.15, 0.95]."""
    from scipy.signal import savgol_coeffs
    return savgol_coeffs(window, order, pos=window - 1, use='dot')


_SG = None


def sg_smooth(x: np.ndarray) -> np.ndarray:
    """Causal SG value at the newest sample; the start is padded with the first frame."""
    global _SG
    if _SG is None:
        _SG = sg_coeffs()
    T = len(x)
    flat = x.reshape(T, -1).astype(np.float64)
    pad = np.vstack([np.repeat(flat[:1], SG_WINDOW - 1, 0), flat])
    out = sum(_SG[k] * pad[k:k + T] for k in range(SG_WINDOW))
    return out.reshape(x.shape)


def ddt(x: np.ndarray) -> np.ndarray:
    """D[x](t) = 30 (xbar(t) - xbar(t - 1)) of the SG-smoothed signal, D[x](0) = 0 (per second)."""
    s = sg_smooth(x)
    d = np.zeros_like(s)
    d[1:] = (s[1:] - s[:-1]) * FPS
    return d


def ema_tau(x: np.ndarray, tau_s: float) -> np.ndarray:
    """E_tau[x](t) = E(t - 1) + a (x(t) - E(t - 1)), a = 1 - exp(-1 / (30 tau)), E(0) = x(0)."""
    a = 1 - np.exp(-1 / (tau_s * FPS))
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = out[t - 1] + a * (x[t] - out[t - 1])
    return out


# ---------------------------------------------------------------------------
# offline path (2.6)
# ---------------------------------------------------------------------------

def interpolate_missing(pix: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Per hand: interior gaps linearly interpolated, leading / trailing gaps hold the nearest detected frame."""
    out = pix.astype(np.float64).copy()
    t = np.arange(len(pix))
    for h in range(pix.shape[1]):
        idx = np.flatnonzero(det[:, h])
        if len(idx) == 0:
            continue
        flat = out[:, h].reshape(len(pix), -1)
        out[:, h] = np.column_stack([np.interp(t, idx, flat[idx, j]) for j in range(flat.shape[1])]
                                    ).reshape(pix[:, h].shape)
    return out


def centred_hampel(x: np.ndarray, half: int = HAMPEL_HALF, n_sig: float = HAMPEL_NSIG) -> np.ndarray:
    """Centred Hampel along axis 0, +-half frames, window truncated at the trial edges."""
    T = len(x)
    flat = x.reshape(T, -1)
    nan = np.full((half, flat.shape[1]), np.nan)
    win = sliding_window_view(np.vstack([nan, flat, nan]), 2 * half + 1, axis=0)      # (T, D, 2 half + 1)
    med = np.nanmedian(win, axis=-1)
    mad = 1.4826 * np.nanmedian(np.abs(win - med[..., None]), axis=-1)
    out = flat.copy()
    bad = (mad > 0) & (np.abs(flat - med) > n_sig * mad)
    out[bad] = med[bad]
    return out.reshape(x.shape)


def fb_ema(x: np.ndarray, alpha: float = EMA_ALPHA) -> np.ndarray:
    """Forward EMA, then the same EMA backwards on the result; each pass starts at its own first sample."""
    return causal_ema(causal_ema(x, alpha)[::-1], alpha)[::-1]


def fb_ema_noise_gain(alpha: float = EMA_ALPHA) -> float:
    """Variance gain of fb_ema on white noise (infinite length): the combined response is |F|^2 with
    F(z) = alpha / (1 - b z^-1), b = 1 - alpha, so the gain is alpha^4 (1 + b^2) / (1 - b^2)^3 (0.1852 for 0.5)."""
    b = 1 - alpha
    return alpha ** 4 * (1 + b * b) / (1 - b * b) ** 3


def offline_keypoints(pix: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Offline keypoints p_off(t): interpolation -> centred Hampel -> forward-backward EMA (target only)."""
    return fb_ema(centred_hampel(interpolate_missing(pix, det)))

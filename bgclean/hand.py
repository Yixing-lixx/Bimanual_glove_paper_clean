"""Single-hand geometry and the target candidates (method sections 2.4, 2.5, 3.1, 3.6).

P is one hand over time, (T, 21, 3) in pixels. Landmarks: 0 wrist, 4 / 8 / 12 / 16 / 20 fingertips (thumb ...
little), 5 / 9 / 13 / 17 finger bases. Every quantity inside one hand uses all three coordinates.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8
TIPS = [4, 8, 12, 16, 20]
PALM = [0, 5, 9, 13, 17]
BASES = [5, 9, 13, 17]
CHAINS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
FOUR = [f * 3 + k for f in (1, 2, 3, 4) for k in (0, 1)]    # MCP and PIP of index..little in the (T, 15) angles
CANDIDATES = ('opening', 'thumb_fingers', 'thumb_index', 'four_finger', 'total_bend')   # PCA1: per unit, later
TARGET = 'thumb_fingers'                                     # y (decision CT11-1a)


def unit(v: np.ndarray) -> np.ndarray:
    """u(v) = v / (|v| + 1e-8) along the last axis."""
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + EPS)


def plane(v: np.ndarray) -> np.ndarray:
    """P(v) = (v_x, v_y, 0)."""
    out = np.array(v, np.float64, copy=True)
    out[..., 2] = 0.0
    return out


def palm_size(P: np.ndarray) -> np.ndarray:
    """l(t): mean distance from the wrist to the four finger bases."""
    return np.linalg.norm(P[:, BASES] - P[:, :1], axis=-1).mean(1)


def hand_length(P: np.ndarray) -> np.ndarray:
    """|p_9 - p_0| per frame; its median over the training trials of the c hand is the scale s (2.4)."""
    return np.linalg.norm(P[:, 9] - P[:, 0], axis=1)


def joint_angles(P: np.ndarray) -> np.ndarray:
    """(T, 15) angles theta_{f,k} in degrees, finger f = thumb..little, joint k = 1..3 along the chain; 180 =
    straight. As the old Jointangles_calculation.joint_angle (zero norms -> 1e-6)."""
    out = np.zeros((len(P), 15))
    for f, chain in enumerate(CHAINS):
        for k in range(1, 4):
            pc = P[:, chain[k - 1]] - P[:, chain[k]]
            cn = P[:, chain[k + 1]] - P[:, chain[k]]
            norms = np.linalg.norm(pc, axis=1) * np.linalg.norm(cn, axis=1)
            norms = np.where(norms == 0, 1e-6, norms)
            out[:, f * 3 + k - 1] = np.degrees(np.arccos(np.clip((pc * cn).sum(1) / norms, -1.0, 1.0)))
    return out


def opening(P: np.ndarray) -> np.ndarray:
    """o(t): mean fingertip-to-wrist distance / palm size."""
    return np.linalg.norm(P[:, TIPS] - P[:, :1], axis=-1).mean(1) / (palm_size(P) + EPS)


def thumb_fingers(P: np.ndarray) -> np.ndarray:
    """y(t): mean distance from the thumb tip to the other four fingertips / palm size (the target)."""
    return np.linalg.norm(P[:, [8, 12, 16, 20]] - P[:, [4]], axis=-1).mean(1) / np.maximum(palm_size(P), EPS)


def palm_normal(P: np.ndarray) -> np.ndarray:
    """n = u((p_5 - p_0) x (p_17 - p_0)) (not orthogonalised)."""
    return unit(np.cross(P[:, 5] - P[:, 0], P[:, 17] - P[:, 0]))


def hand_frame(P: np.ndarray) -> np.ndarray:
    """R(t), (T, 3, 3), rows = x, y, z axes: x = u(p_9 - p_0), z = palm normal orthogonalised (2.5)."""
    x = unit(P[:, 9] - P[:, 0])
    z = unit(np.cross(P[:, 5] - P[:, 0], P[:, 17] - P[:, 0]))
    y = unit(np.cross(z, x))
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def candidates(P: np.ndarray, ang: np.ndarray | None = None) -> np.ndarray:
    """(T, 5) target candidates in CANDIDATES order, oriented so that larger = more open (3.6). PCA1 of the joint
    angles is the sixth candidate; it depends on the unit's frames and is computed later (T11)."""
    if ang is None:
        ang = joint_angles(P)
    ell = np.maximum(palm_size(P), EPS)
    bend = 180.0 - ang
    return np.column_stack([opening(P), thumb_fingers(P), np.linalg.norm(P[:, 8] - P[:, 4], axis=1) / ell,
                            -bend[:, FOUR].mean(1), -bend.sum(1)])

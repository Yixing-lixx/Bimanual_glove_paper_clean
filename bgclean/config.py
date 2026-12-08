"""Paths and global constants shared by every step.

Paths come from environment variables so that nothing machine-specific is hard-coded:
    BG_VIDEO_ROOT  root folder holding p1/ ... p10/ with bp/ and cs/ subfolders of trial videos (required)
    BG_OUT         root folder for all generated data and results (default: <repo>/out)
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / 'results'                          # committed analysis results (statistics, S10)
TABLES = REPO / 'p' / 'tables'                      # committed paper tables, csv + tex (CT14-2)
FIGURES = REPO / 'p' / 'figures'                    # committed paper figures (CT14-2)

FPS = 30.0                                          # nominal frame rate; every time quantity uses it
PARTICIPANTS = [f'p{i}' for i in range(1, 11)]
TASKS = ('bp', 'cs')
MISSING_GROUPS = {('p1', 'cs')}                     # p1 did not perform cs
N_VIDEOS = 286                                      # expected number of trial videos


def video_root() -> Path:
    root = os.environ.get('BG_VIDEO_ROOT')
    if not root:
        raise RuntimeError('Set BG_VIDEO_ROOT to the folder that holds p1/ ... p10/ (see data/README.md).')
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise RuntimeError(f'BG_VIDEO_ROOT does not exist: {root}')
    return root


def out_root() -> Path:
    return Path(os.environ.get('BG_OUT', REPO / 'out')).expanduser().resolve()


def step_dir(step: str) -> Path:
    """Output folder of one step, e.g. step_dir('s0') -> <BG_OUT>/s0 (created if missing)."""
    d = out_root() / step
    d.mkdir(parents=True, exist_ok=True)
    return d

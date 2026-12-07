"""S0: list every raw trial video with its resolution, frame rate and decoded frame count.

Input:  BG_VIDEO_ROOT/p*/{bp,cs}/'<task> (<n>).mp4'   (286 videos; p1 has no cs)
Output: <BG_OUT>/s0/manifest.csv   one row per video: trial_id, participant, task, index, path (relative to
                                   BG_VIDEO_ROOT), width, height, fps_container, n_frames_header, n_frames
                                   (frames that decode), duration_s (= n_frames / 30)
        <BG_OUT>/s0/groups.csv     one row per participant × task: counts, resolutions, fps and duration ranges
        <BG_OUT>/s0/params.json    video root, library versions
The script stops with an error if the folder layout differs from the expected one.

Run:  python scripts/s0_inventory.py           (with BG_VIDEO_ROOT set; BG_OUT optional)
"""

import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from bgclean import config as C  # noqa: E402
from bgclean.inventory import build_manifest, group_summary  # noqa: E402


def main():
    root, out = C.video_root(), C.step_dir('s0')
    m = build_manifest(root)
    g = group_summary(m)
    m.to_csv(out / 'manifest.csv', index=False)
    g.to_csv(out / 'groups.csv', index=False)
    json.dump({'video_root': str(root), 'python': platform.python_version(), 'opencv': cv2.__version__,
               'platform': platform.platform(), 'nominal_fps': C.FPS},
              open(out / 'params.json', 'w'), indent=2)

    res = m.groupby(['width', 'height']).size()
    print(f'{len(m)} videos in {len(g)} participant-task groups -> {out}')
    print('resolutions:', ', '.join(f'{w}x{h}: {n}' for (w, h), n in res.items()))
    print(f"container fps: {m.fps_container.min():.2f}-{m.fps_container.max():.2f}; "
          f"duration (at 30 fps): {m.duration_s.min():.2f}-{m.duration_s.max():.2f} s")
    diff = m[m.n_frames != m.n_frames_header]
    print(f'videos whose decoded frame count differs from the header: {len(diff)}')
    print(g.to_string(index=False, float_format=lambda v: f'{v:.2f}'))


if __name__ == '__main__':
    main()

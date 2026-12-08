import os
import sys

# OpenCV's Media Foundation camera backend opens in ~9 s with its hardware transforms on and in ~0.7 s with them
# off (lab PC, 1280×720, 2026-11-21); read when the backend starts, so it is set before anything opens a camera.
os.environ.setdefault('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS', '0')

# One OpenMP thread in the console's processes (CO6-1), read when the OpenMP runtime loads (with scikit-learn), so
# it is set first. Direct-GB (HistGradientBoosting) otherwise spreads its one-row prediction of every frame over all
# cores; the idle threads then spin and take CPU from the MediaPipe detection threads (O6, lab PC, 2026-12-08: with
# Direct-GB camera frame -> landmarks took 51 ms instead of 25 ms and camera frame -> y-hat 71 ms instead of 30 ms).
# Predictions do not change. The training workers set their own limit (train_worker.THREADS).
os.environ.setdefault('OMP_NUM_THREADS', '1')


def _no_power_throttling():
    """Opt this process out of Windows power throttling (EcoQoS). Windows throttles a process whose window is not in
    the foreground (the page's terminal, while the browser is): on the lab PC (i7-13700H, 6 performance + 8
    efficiency cores) MediaPipe with 2 detectors then ran at 18 fps instead of 74 fps (106 vs 25 ms a frame,
    2026-11-26), so at 30 fps the detectors fell 1.7 s behind and dropped a third of the frames (D30). Execution
    speed and timer resolution are both opted out; a no-op elsewhere."""
    if sys.platform != 'win32':
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class State(ctypes.Structure):
            _fields_ = [('Version', wintypes.ULONG), ('ControlMask', wintypes.ULONG), ('StateMask', wintypes.ULONG)]

        k32 = ctypes.WinDLL('kernel32')                               # own instance: setting restype on the shared
        k32.GetCurrentProcess.restype = wintypes.HANDLE               # windll.kernel32 broke train_worker (D30)
        s = State(1, 0x1 | 0x4, 0)                                    # EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION: off
        return bool(k32.SetProcessInformation(wintypes.HANDLE(k32.GetCurrentProcess()), 4,  # ProcessPowerThrottling
                                              ctypes.byref(s), ctypes.sizeof(s)))
    except Exception:
        return False


POWER_THROTTLING_OFF = _no_power_throttling()

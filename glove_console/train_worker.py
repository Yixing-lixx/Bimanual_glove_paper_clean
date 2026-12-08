"""Initializer of the training worker processes (glove_console/deploy.py make_pool / train_session).

Runs first in each new worker: thread limits into the environment before numpy and scikit-learn load (without
them every worker's HistGradientBoosting uses all cores, and 8 workers oversubscribe the machine about tenfold),
below-normal priority (the console's camera, policy and output threads come first), then the imports of the
training jobs. Eight workers importing at once take about 30 s on this machine (3.5 s alone), so the console
starts the pool before training is asked for (glove_console/console.py) and it is warm by then.
"""

import os

THREADS = 2


def init():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = str(THREADS)
    if os.name == 'nt':
        import ctypes
        k32 = ctypes.WinDLL('kernel32')                               # own instance: windll.kernel32 is shared
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
    from threadpoolctl import threadpool_limits                      # libraries already loaded, if any
    threadpool_limits(THREADS)
    import glove_console.deploy                                      # noqa: F401  (the jobs' modules)
    import sklearn.ensemble                                          # noqa: F401  (Direct-GB, imported in the job)
    import sklearn.mixture                                           # noqa: F401  (GMR)

"""Training of the console's policies (decision CO1-1): this repository's fold transforms and the seven models of
bgclean.policy, fitted on all trials of a unit (a bundle) and evaluated leave one trial out, and Direct-LSTM (O1.a,
CO9-1c).

A bundle is bgclean.policy.fit_fold on every trial of the unit, with k chosen on all of them as in S6 (StateTransform
fitted on all trials, phases.select_k on [z_rel, phi]); fit_bundle(..., exclude=i) is fold i of S7 itself. The
output range of the console's proportional command comes from the training target: y_lo / y_hi = 5th / 95th
percentile of y on frames with the a hand detected.

Trials come from
- console recordings (train, what the training page runs): collection trials of one task and a hand from one or
  more sessions (trial_recs). Per trial, the S3 / S5 steps (trial_data): causal keypoints of the policy input,
  feature parts, the target y from the offline keypoints of the bare a hand (MediaPipe), scoring mask = a hand
  detected. With the wrist patches worn (a_input 'colour'), the a wrist of the policy input is the patch + offset,
  each trial composed with the offset of its own session (wrist.compose; offset = median of MediaPipe p0 - patch over
  that session's trials), the input the control page has once the a hand wears the glove. Trial set as S2 (CT4-1b):
  trials shorter than half the median length are left out, then at most 15 with the highest share of frames with
  both hands detected (select_trials).
- the paper data p1-p10 (paper_unit, O5): the 38 units of S2 with their S5 parts and S3 target and mask, k from S6;
  bundles in <BG_OUT>/deploy/<unit>.pkl (not committed). paper_results shows S7's leave-one-trial-out results.

Direct-LSTM (fit_lstm, bgclean.sequence.fit_unit): T10's three pretraining runs of one participant (the unit's own
participant for p1-p10, config.LSTM_PRETRAINED for a session; their pretraining set leaves that participant out), each
fine-tuned on the trials as T10 fine-tunes a test fold (q = seq_raw / s with s from the same trials, full batch,
AdamW 3e-4, the run's own n* steps, torch seeded 100 r + participant index), y-hat averaged over the three; on the
GPU when there is one, else on the CPU (~1.2 s a step with 2 threads). bundle['lstm'] holds the fine-tuned weights;
without T10's weights (<BG_OUT>/s7/lstm_states, scripts/s7_lstm.py --states) a bundle has no Direct-LSTM.

Session training runs in worker processes (make_pool, glove_console/train_worker.py: below-normal priority,
2 threads each): the trials' parts (one job per trial), k on all trials, the bundle on all trials (alone, so it is
ready sooner; saved at once), then every leave-one-trial-out fold in parallel (S7's protocol, original tempo).
Direct-LSTM is fitted on all trials once that bundle is saved (added to it and saved again); its folds run in one
job on the GPU (one CUDA context) or one job per fold on the CPU. The pooled leave-one-out R2 and RMSE of each model
are then added to the bundle (info['offline_r2'], ['offline_rmse']); below RELIABLE_R2 the model is flagged
unreliable. Which model an experiment uses is set by its protocol (O9) and chosen on the control page, never by R2
(O4). Saved in models/ of the chosen session: <task>_a<hand>.pkl, _report.json (report) and _loo.pkl (every held-out
trial's y and y-hat); an earlier model there is moved to models/old/ first.

Run:  python -m glove_console.deploy [p2_bp_cL ...]                        (p1-p10 bundles; default: all 38 units)
      python -m glove_console.deploy --session 20261208_S01 --task bp --hand R [--no-loo]
"""

import argparse
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bgclean import config as BC
from bgclean import data as DA
from bgclean import evaluation as EV
from bgclean import features as F
from bgclean import hand as H
from bgclean import phases as PH
from bgclean import preprocess as PP
from bgclean import sequence as SQ
from bgclean.policy import MODELS, fit_fold, predict
from glove_console import config as C
from glove_console import session as SS
from glove_console import wrist as W

MIN_TRIALS = C.MIN_TRIALS
MIN_PATCH = SS.MIN_PATCH                                             # share of frames with the wrist patch found
RELIABLE_R2 = 0.3                                                    # best leave-one-out R2 below this: unreliable
FORMAT = 'bgclean-1'                                                 # bundle layout; older console bundles differ
JOB_TIMEOUT = 900                                                    # s; a multiprocessing.Pool waits forever on a
                                                                     # worker that died, so every wait is bounded


# ---------------------------------------------------------------------------
# one trial, one unit
# ---------------------------------------------------------------------------

def trial_data(raw, wh, c, x=None):
    """S3 + S5 of one trial: raw (T, 2, 21, 3) MediaPipe landmarks in the anatomical slots (bare hands, the target),
    x the policy input (raw itself, or raw with the colour wrist, wrist.compose). Returns {'parts', 'y', 'mask'}."""
    x = raw if x is None else x
    P = PP.causal_preprocess(PP.to_pixels(x, *wh), PP.detection(x))
    det = PP.detection(raw)
    y = H.thumb_fingers(PP.offline_keypoints(PP.to_pixels(raw, *wh), det)[:, 1 - c])
    return {'parts': F.trial_parts(P, c, int(wh[0])), 'y': y, 'mask': det[:, 1 - c].copy()}


def resolution(whs):
    """Pixels of the online frames: the resolution of most training trials (p2 mixes 1920x1080 and 1280x720)."""
    vals, counts = np.unique(np.array(whs), axis=0, return_counts=True)
    return {'wh': tuple(int(v) for v in vals[np.argmax(counts)]),
            'wh_all': {f'{w}x{h}': int(n) for (w, h), n in zip(vals, counts)}}


def select_trials(lens, both, max_trials=C.MAX_TRIALS, short_fraction=0.5):
    """The S2 rule (CT4-1b, bgclean.trials.select_trials) on a list of trials in recording order: drop trials shorter
    than short_fraction x the median length, then keep at most max_trials with the highest share of frames with both
    hands detected (ties: the earlier trial). Returns (kept indices in order, {index: reason})."""
    lens, both = np.asarray(lens, float), np.asarray(both, float)
    med = np.median(lens)
    why = {i: f'shorter than {short_fraction:g} x median length' for i in range(len(lens))
           if lens[i] < short_fraction * med}
    rest = [i for i in range(len(lens)) if i not in why]
    if len(rest) > max_trials:
        order = sorted(rest, key=lambda i: (-both[i], i))
        for i in order[max_trials:]:
            why[i] = f'not in the {max_trials} with the highest both-hands rate'
    return [i for i in range(len(lens)) if i not in why], why


def unit_k(trials):
    """k_rel of S6 on all trials: StateTransform on all of them, select_k on [z_rel, phi]. Returns (k, curve)."""
    warnings.filterwarnings('ignore')
    parts = [t['none']['parts'] for t in trials]
    st = F.StateTransform().fit(parts)
    sel = PH.select_k(PH.add_time([st.transform(p)['z_rel'] for p in parts]))
    return sel['k'], {int(K): v for K, v in sel['curve'].items()}


def fit_bundle(trials, k, info, exclude=None):
    """bgclean.policy.fit_fold on every trial but `exclude` (None: all of them)."""
    warnings.filterwarnings('ignore')
    tr = [t for j, t in enumerate(trials) if j != exclude]
    fit = fit_fold(tr, k)
    ym = np.concatenate([t['none']['y'][t['none']['mask']] for t in tr])
    return {'format': FORMAT, 'fit': fit,
            'info': {**info, 'n_trials': len(tr), 'excluded': exclude, 'k': int(k), **fit['meta'],
                     'fitted': time.strftime('%Y-%m-%d %H:%M')},
            'y_range': (float(np.percentile(ym, 5)), float(np.percentile(ym, 95))),
            'y_minmax': (float(ym.min()), float(ym.max()))}


def predict_trial(b, parts):
    """Every model of bundle b on one trial at once (= online.Policy frame by frame)."""
    out = predict(b['fit'], parts)[0]
    if b.get('lstm'):
        out[C.LSTM] = SQ.predict_unit(b['lstm'], [parts['seq_raw']])[0]
    return out


_PRE = {}


def lstm_pretrained(q):
    """T10's pretrained runs of participant q (cached per process), or None if their weights are not there."""
    if q not in _PRE:
        try:
            _PRE[q] = SQ.pretrained(q, C.LSTM_STATES)
        except FileNotFoundError:
            _PRE[q] = None
    return _PRE[q]


def lstm_available(q):
    return all((C.LSTM_STATES / f'{q}_s{r}.npz').exists() for r in SQ.SEEDS)


def fit_lstm(trials, q, exclude=None, dev=None):
    """Direct-LSTM of every trial but `exclude`, from T10's pretraining of participant q (module docstring)."""
    pre = lstm_pretrained(q)
    if pre is None:
        return None
    tr = [t['none'] for j, t in enumerate(trials) if j != exclude]
    t0 = time.time()
    out = SQ.fit_unit(pre, [v['parts']['seq_raw'] for v in tr], [v['y'] for v in tr], F.scale([v['parts'] for v in tr]),
                      dev)
    out.update(pretrained=q, n_star=[r['n_star'] for r in pre], seconds=round(time.time() - t0, 1))
    return out


def lstm_fit_job(job):
    trials, q = job
    return fit_lstm(trials, q)


def lstm_loo_job(job):
    """Direct-LSTM folds `folds` (in this order): [(i, frames with the a hand detected, y, {'Direct-LSTM': y-hat})]."""
    trials, q, folds = job
    out = []
    for i in folds:
        v = trials[i]['none']
        m = v['mask']
        pred = SQ.predict_unit(fit_lstm(trials, q, exclude=i), [v['parts']['seq_raw']])[0]
        out.append((i, np.flatnonzero(m), v['y'][m], {C.LSTM: pred[m]}))
    return out


def lstm_jobs(trials, q):
    """The leave-one-out jobs of Direct-LSTM: one with every fold on the GPU (one CUDA context), else one per fold."""
    folds = list(range(len(trials)))
    return [(trials, q, folds)] if SQ.device() == 'cuda' else [(trials, q, [i]) for i in folds]


def pooled(folds):
    """folds: [(y, {model: y-hat})] on the frames with the a hand detected -> ({model: R2}, {model: RMSE}), pooled
    over all of them (bgclean.evaluation.r2_rmse)."""
    y = np.concatenate([f[0] for f in folds])
    r2, rmse = {}, {}
    for m in folds[0][1]:
        r2[m], rmse[m] = EV.r2_rmse(y, np.concatenate([f[1][m] for f in folds]))
    return r2, rmse


def loo_job(job):
    """Fold i: fit without trial i, predict it. Returns (i, frames with the a hand detected, y, {model: y-hat})."""
    trials, k, info, i = job
    b = fit_bundle(trials, k, info, exclude=i)
    v = trials[i]['none']
    m = v['mask']
    return i, np.flatnonzero(m), v['y'][m], {name: p[m] for name, p in predict_trial(b, v['parts']).items()}


def fit_job(job):
    trials, k, info = job
    return fit_bundle(trials, k, info)


# ---------------------------------------------------------------------------
# console recordings
# ---------------------------------------------------------------------------

def trial_recs(dirs, task, a_hand, log=print):
    """Recorded collection trials (folders) -> [{'tid': 'session/trial', 'session', 'raw', 'wh', 'patch'}] with the
    landmarks in the anatomical slots (session.landmarks); folders of another task or a hand, control trials and
    folders without landmarks are left out (logged)."""
    out = []
    for d in dirs:
        meta = SS.read_json(d / 'meta.json')
        tid = f'{d.parent.name}/{d.name}'
        if not isinstance(meta, dict) or not (d / 'landmarks.npy').exists():
            log(f'not used, no meta.json or landmarks: {tid}')
            continue
        if SS.kind_of(meta) != 'collect' or meta.get('task') != task or SS.a_hand_of(meta) != a_hand:
            log(f'not used, not a collection trial of {task} a={a_hand}: {tid}')
            continue
        out.append({'tid': tid, 'session': d.parent.name, 'raw': SS.landmarks(d, meta), 'wh': tuple(meta['wh']),
                    'patch': np.load(d / 'patch.npy') if (d / 'patch.npy').exists() else None})
    return out


def patch_rate(r):
    p = r['patch']
    return 0.0 if p is None or not len(p) else float((~np.isnan(p).any(1)).mean())


def unit_trial(job):
    """One recorded trial -> (tid, trial in the S8 'none' layout or None, reason if None). offset None: the a wrist
    from MediaPipe, else the colour wrist with this offset."""
    tid, raw, patch, wh, c, offset = job
    x = W.compose(raw, patch, offset, wh, c) if offset is not None else raw
    det, det_x = PP.detection(raw), PP.detection(x)
    if not det[:, 1 - c].any():
        return tid, None, 'a hand never detected'
    if not det_x.any(0).all():
        return tid, None, 'a hand or c hand never detected'
    return tid, {'trial_id': tid, 'wh': wh, 'n': len(raw), 'both': float(det.all(1).mean()),
                 'none': trial_data(raw, wh, c, x)}, None


def recorded_unit(recs, task, a_hand, source, a_input='auto', log=print, pmap=map):
    """Recorded trials (trial_recs, possibly from several sessions) -> (trials in the S8 'none' layout, info).

    a_input: what the model gets as the a wrist. 'colour': the colour-patch wrist (wrist.compose with the offset of
    the trial's own session = median p0 - patch over that session's trials); 'hand': MediaPipe's p0, as the paper
    models. 'auto': 'colour' when at least MIN_TRIALS trials have the patch found on MIN_PATCH of their frames (only
    those are used then), else 'hand'. The target y is always the bare a hand's from MediaPipe. source: the session
    the model belongs to. pmap: map over the trials (a process pool's in training). Trial set: select_trials."""
    c = C.c_slot(a_hand)
    dropped = []
    with_patch = [r for r in recs if patch_rate(r) >= MIN_PATCH]
    if a_input == 'auto':
        a_input = 'colour' if len(with_patch) >= MIN_TRIALS else 'hand'
    extra = {'a_input': a_input}
    offs = {}
    if a_input == 'colour':
        for r in recs:
            if patch_rate(r) < MIN_PATCH:
                dropped.append((r['tid'], f'wrist patch found on < {MIN_PATCH:.0%} of the frames'))
        recs = with_patch
        for s in sorted({r['session'] for r in recs}):
            rs = [r for r in recs if r['session'] == s]
            off, n = W.patch_offset([r['raw'] for r in rs], [r['patch'] for r in rs], [r['wh'] for r in rs], c)
            if off is None:
                dropped += [(r['tid'], 'no frame of its session with both the patch and MediaPipe\'s a hand') for r in rs]
                continue
            offs[s] = [float(off[0]), float(off[1])]
            log(f'{s}: offset p0 - patch ({off[0] * rs[0]["wh"][0]:.0f}, {off[1] * rs[0]["wh"][1]:.0f}) px '
                f'from {n} frames of {len(rs)} trials')
        recs = [r for r in recs if r['session'] in offs]
        if not recs:
            raise RuntimeError('no trial with both the wrist patch and MediaPipe\'s a hand')
        extra.update(wrist_offsets=offs, wrist_offset=offs.get(source, next(iter(offs.values()))),
                     patch_rate=float(np.mean(np.concatenate([~np.isnan(r['patch']).any(1) for r in recs]))))
    elif with_patch:
        log(f'a wrist from MediaPipe: only {len(with_patch)} trials with the wrist patch (need {MIN_TRIALS})')
    trials = []
    jobs = [(r['tid'], r['raw'], r['patch'], r['wh'], c, offs.get(r['session'])) for r in recs]
    for tid, t, why in pmap(unit_trial, jobs):
        if t is None:
            dropped.append((tid, why))
        else:
            trials.append(t)
    if trials:
        keep, why = select_trials([t['n'] for t in trials], [t['both'] for t in trials])
        dropped += [(trials[i]['trial_id'], w) for i, w in sorted(why.items())]
        trials = [trials[i] for i in keep]
    for tid, why in dropped:
        log(f'not used, {why}: {tid}')
    if not trials:
        return [], None
    sessions = sorted({t['trial_id'].split('/', 1)[0] for t in trials})
    return trials, {'source': source, 'task': task, 'a_hand': a_hand, 'c_slot': c,
                    'unit': C.unit_name(source, task, c), **resolution([t['wh'] for t in trials]),
                    'tids': [t['trial_id'] for t in trials], 'sessions': sessions, 'dropped': dropped, **extra}


def make_pool(workers=None):
    """Training worker processes (glove_console/train_worker.py); started up front, warm once their initializer
    has imported the jobs' modules. multiprocessing.Pool rather than ProcessPoolExecutor: the executor's on-demand
    spawning broke its call queue on the lab PC (WinError 6 'handle is invalid' in a worker) when 8 workers started
    at once."""
    import multiprocessing as mp
    from glove_console import train_worker
    n_cpu = os.cpu_count() or 4
    return mp.get_context('spawn').Pool(workers or max(2, min(8, n_cpu // 2 - 2)), initializer=train_worker.init)


def _imap(pool, fn, items, ordered=True):
    it = (pool.imap if ordered else pool.imap_unordered)(fn, items)
    for _ in range(len(items)):
        yield it.next(JOB_TIMEOUT)


def fit_recorded(recs, task, a_hand, source, save_fn, a_input='auto', loo=True, log=print, on_model=None,
                 on_progress=None, pool=None):
    """Bundle of recorded trials (module docstring). save_fn(bundle, loo_results or None) -> file, called once the
    bundle is fitted and again after the leave-one-out evaluation; on_model(file, bundle) as soon as it is saved;
    on_progress(stage, done, total) with stage 'prep', 'fit', 'loo'; pool: a make_pool() to use (else one is made
    and closed here). Returns (file, bundle)."""
    own = pool is None
    pool = pool or make_pool()
    t0 = time.time()
    res = []
    try:
        on_progress and on_progress('prep', 0, 0)
        trials, info = recorded_unit(recs, task, a_hand, source, a_input, log=log,
                                     pmap=lambda fn, items: _imap(pool, fn, list(items)))
        if len(trials) < MIN_TRIALS:
            raise RuntimeError(f'{task} a={a_hand}: {len(trials)} usable trials, need at least {MIN_TRIALS}')
        k, curve = pool.apply_async(unit_k, (trials,)).get(JOB_TIMEOUT)
        info['k_curve'] = curve
        n = len(trials)
        log(f'{n} trials from {", ".join(info["sessions"])}, a wrist from '
            + ('the colour patches' if info['a_input'] == 'colour' else 'MediaPipe') + f'; k {k}; {time.time() - t0:.0f} s')
        on_progress and on_progress('fit', 0, n)
        q = C.LSTM_PRETRAINED
        use_lstm = lstm_available(q)
        info['lstm_pretrained'] = q if use_lstm else None
        b = pool.apply_async(fit_job, ((trials, k, info),)).get(JOB_TIMEOUT)    # alone: usable sooner
        b['info'].update(offline_r2={}, t_model=round(time.time() - t0, 1))
        f = save_fn(b, None)
        log(f'saved {f.name}: y range {b["y_range"][0]:.3f}-{b["y_range"][1]:.3f}; {time.time() - t0:.0f} s')
        on_model and on_model(f, b)
        lstm_fit, lstm_res = None, []
        if use_lstm:
            lstm_fit = pool.apply_async(lstm_fit_job, ((trials, q),))
            if loo:
                lstm_res = [pool.apply_async(lstm_loo_job, (j,)) for j in lstm_jobs(trials, q)]
        else:
            log(f'no {C.LSTM}: T10 weights of {q} not in {C.LSTM_STATES} (scripts/s7_lstm.py --states)')
        if loo:
            on_progress and on_progress('loo', 0, n)
            for r in _imap(pool, loo_job, [(trials, k, info, i) for i in range(n)], ordered=False):
                res.append(r)
                on_progress and on_progress('loo', len(res), n)
        if lstm_fit is not None:                                      # Direct-LSTM is never fatal to the rest
            try:
                lstm = lstm_fit.get(JOB_TIMEOUT)
            except Exception as e:
                lstm = None
                log(f'{C.LSTM} not added: {e!r}')
            if lstm:
                b['lstm'] = lstm
                b['info']['t_lstm'] = round(time.time() - t0, 1)
                f = save_fn(b, None)
                log(f'{C.LSTM} added ({lstm["dev"]}, n* {lstm["n_star"]}, {lstm["seconds"]:.0f} s); '
                    f'{time.time() - t0:.0f} s')
                on_model and on_model(f, b)
        by_fold = {}
        try:
            for job in lstm_res:
                for i, fr, y, pred in job.get(JOB_TIMEOUT * len(trials)):
                    by_fold[i] = pred
        except Exception as e:
            by_fold = {}
            log(f'{C.LSTM} leave-one-out failed: {e!r}')
        if b.get('lstm') and res and len(by_fold) == n:
            res = [(i, fr, y, {**pred, **by_fold[i]}) for i, fr, y, pred in res]
    finally:
        if own:
            pool.terminate()
    if res:
        res.sort(key=lambda r: r[0])
        r2, rmse = pooled([(r[2], r[3]) for r in res])
        b['info'].update(offline_r2=r2, offline_rmse=rmse, offline_r2_kind=f'{n} 个 trial 逐个留一',
                         t_total=round(time.time() - t0, 1))
        f = save_fn(b, [{'tid': trials[i]['trial_id'], 'frames': fr, 'y': y, 'pred': pred} for i, fr, y, pred in res])
        best = max((m for m in C.LEARNED if m in r2), key=r2.get)
        log(f'leave-one-out R2: {best} {r2[best]:.3f} (best); {time.time() - t0:.0f} s')
    return f, b


def report(b):
    """Summary of a session bundle for the training and control pages (models/<task>_a<hand>_report.json)."""
    i = b['info']
    r2, rmse = i.get('offline_r2') or {}, i.get('offline_rmse') or {}
    best = max((m for m in C.LEARNED if m in r2), key=r2.get, default=None)
    return {'format': FORMAT, 'session': i['source'], 'task': i['task'], 'a_hand': i['a_hand'], 'fitted': i['fitted'],
            'n_trials': i['n_trials'], 'trials': i['tids'], 'sessions': i.get('sessions'),
            'dropped': [list(d) for d in i.get('dropped', [])], 'a_input': i.get('a_input'),
            'wrist_offsets': i.get('wrist_offsets'), 'patch_rate': i.get('patch_rate'), 'k': i['k'],
            'k_curve': i.get('k_curve'), 's': i.get('s'), 'f_rel_kept': i.get('f_rel_kept'),
            'lstm': None if not b.get('lstm') else {k: b['lstm'][k] for k in ('pretrained', 'n_star', 'dev', 'seconds')},
            'wh': list(i['wh']), 'y_range': list(b['y_range']), 'r2': r2, 'rmse': rmse, 'best': best,
            'best_r2': r2.get(best) if best else None, 'threshold': RELIABLE_R2,
            'reliable': None if best is None else bool(r2[best] >= RELIABLE_R2),
            't_model': i.get('t_model'), 't_lstm': i.get('t_lstm'), 't_total': i.get('t_total')}


def save_session_model(session, task, a_hand, b, loo=None, keep_old=True):
    """models/<task>_a<hand>.pkl (+ _report.json, + _loo.pkl) of a session; with keep_old, files of an earlier
    training are moved to models/old/ first, named with their time."""
    f = SS.model_file(session, task, a_hand)
    rep, loo_f = SS.report_file(session, task, a_hand), SS.loo_file(session, task, a_hand)
    f.parent.mkdir(parents=True, exist_ok=True)
    if keep_old and f.exists():
        stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime(f.stat().st_mtime))
        (f.parent / 'old').mkdir(exist_ok=True)
        for g in (f, rep, loo_f):
            if g.exists():
                os.replace(g, f.parent / 'old' / f'{g.stem}_{stamp}{g.suffix}')
    tmp = f.with_name(f.name + '.tmp')
    pickle.dump(b, open(tmp, 'wb'))
    os.replace(tmp, f)
    SS.write_json(rep, report(b))
    if loo is not None:
        pickle.dump({'trials': loo, 'methods': list(loo[0]['pred']) if loo else []}, open(loo_f, 'wb'))
    elif loo_f.exists():
        loo_f.unlink()                                                # a new bundle: the old evaluation no longer applies
    return f


def train(trials, task, a_hand, out_session, a_input='auto', loo=True, log=print, on_model=None, on_progress=None,
          pool=None):
    """What the training page runs: trials = [(session, trial folder)] of collection trials (any sessions); the
    model goes to models/ of out_session. Returns (file, bundle)."""
    recs = trial_recs([SS.trial_dir(s, t) for s, t in trials], task, a_hand, log)
    first = [True]

    def save_fn(b, res):
        f = save_session_model(out_session, task, a_hand, b, res, keep_old=first[0])
        first[0] = False
        return f
    return fit_recorded(recs, task, a_hand, out_session, save_fn, a_input, loo, log, on_model, on_progress, pool)


# ---------------------------------------------------------------------------
# paper data p1-p10 (O5)
# ---------------------------------------------------------------------------

def paper_unit(unit):
    """The S2 unit's trials in the S8 'none' layout (S5 parts, S3 target and mask, as S7 uses them) and its info."""
    row = DA.unit_row(unit)
    c, a = int(row['c_slot']), int(row['a_slot'])
    trials = []
    for tid in DA.trial_ids(row):
        z = DA.s3(tid, ('y', 'det', 'width', 'height'))
        trials.append({'trial_id': tid, 'wh': (int(z['width']), int(z['height'])),
                       'none': {'parts': DA.parts(tid, c), 'y': z['y'][:, a], 'mask': z['det'][:, a]}})
    info = {'source': row['participant'], 'task': row['task'], 'a_hand': C.a_hand_of(c), 'c_slot': c, 'unit': unit,
            **resolution([t['wh'] for t in trials]), 'tids': [t['trial_id'] for t in trials], 'a_input': 'hand'}
    return trials, info


def paper_k(unit):
    """k_rel of the unit (S6)."""
    import pandas as pd
    return int(pd.read_csv(BC.out_root() / 's6' / 'k.csv').set_index('unit').loc[unit, 'k_rel'])


def offline_results(unit, metric='R2'):
    """{model: R2 (or RMSE)} of the unit in S7 (leave one trial out, original tempo), the eight console models."""
    import pandas as pd
    f = C.PAPER_S7 / 'units.csv'
    if not f.exists():
        return {}
    df = pd.read_csv(f)
    df = df[(df.unit == unit) & (df.tempo == 'none') & df.model.isin(C.LEARNED)]
    return {r.model: float(getattr(r, metric)) for r in df.itertuples()}


def build_paper(unit, force=False):
    """<BG_OUT>/deploy/<unit>.pkl: the bundle of all the unit's trials (Direct-LSTM from T10's pretraining of the unit's
    participant), with S7's leave-one-out results."""
    f = C.DEPLOY / f'{unit}.pkl'
    if f.exists() and not force:
        return f
    trials, info = paper_unit(unit)
    q = info['source']
    info['lstm_pretrained'] = q if lstm_available(q) else None
    b = fit_bundle(trials, paper_k(unit), info)
    if info['lstm_pretrained']:
        b['lstm'] = fit_lstm(trials, q)
    b['info'].update(offline_r2=offline_results(unit), offline_rmse=offline_results(unit, 'RMSE'),
                     offline_r2_kind='论文 S7 留一（原始节奏）')
    C.DEPLOY.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + '.tmp')
    pickle.dump(b, open(tmp, 'wb'))
    os.replace(tmp, f)
    return f


def paper_results(unit):
    """S7's leave-one-trial-out results of one unit (original tempo), in the layout of a session model's report and
    _loo.pkl, for the training page."""
    row = DA.unit_row(unit)
    r2 = offline_results(unit)
    best = max((m for m in C.LEARNED if m in r2), key=r2.get, default=None)
    out = {'session': row['participant'], 'task': row['task'], 'a_hand': C.a_hand_of(int(row['c_slot'])),
           'unit': unit, 'r2': r2, 'rmse': offline_results(unit, 'RMSE'), 'best': best,
           'best_r2': r2.get(best) if best else None, 'threshold': RELIABLE_R2,
           'reliable': None if best is None else bool(r2[best] >= RELIABLE_R2),
           'deployed': (C.DEPLOY / f'{unit}.pkl').exists()}
    loo = []
    f = C.PAPER_S7 / 'pred' / f'{unit}.npz'
    if f.exists():
        with np.load(f) as z:
            for tid in z['trial_ids']:
                m = z[f'{tid}_none_mask'].astype(bool)
                loo.append({'tid': f'{row["participant"]}/{tid}', 'frames': np.flatnonzero(m),
                            'y': z[f'{tid}_none_y'][m].astype(float),
                            'pred': {name: z[f'{tid}_none_pred_{name}'][m].astype(float) for name in C.LEARNED}})
    out['n_trials'] = len(loo)
    out['trials'] = [t['tid'] for t in loo]
    return out, {'trials': loo, 'methods': list(C.LEARNED) if loo else []}


def paper_units():
    """The 38 units of S2 that have S7 results: [{'unit', 'source', 'task', 'a_hand', 'deployed'}]."""
    try:
        units = DA.units()
    except FileNotFoundError:
        return []
    out = []
    for r in units.itertuples():
        if (C.PAPER_S7 / 'pred' / f'{r.unit}.npz').exists():
            out.append({'unit': r.unit, 'source': r.participant, 'task': r.task,
                        'a_hand': C.a_hand_of(int(r.c_slot)), 'deployed': (C.DEPLOY / f'{r.unit}.pkl').exists()})
    return sorted(out, key=lambda u: (int(u['source'][1:]), u['task'], u['a_hand']))


def _build(unit):
    t0 = time.time()
    f = build_paper(unit, force=True)
    return unit, str(f), round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('units', nargs='*', help='paper units (default: all of S2)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--session')
    ap.add_argument('--task', choices=C.TASKS)
    ap.add_argument('--hand', choices=('L', 'R'), help='a hand (glove) of the session trials, anatomical')
    ap.add_argument('--no-loo', action='store_true', help='session: skip the leave-one-trial-out evaluation')
    a = ap.parse_args()
    if a.session:                                                     # its collection trials marked for training
        rows = SS.trials(a.session, kind='collect', task=a.task, a_hand=a.hand)
        train([(a.session, r['name']) for r in rows if r['use'] and r['has_landmarks']], a.task, a.hand, a.session,
              loo=not a.no_loo)
        return
    units = a.units or [u['unit'] for u in paper_units()]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for unit, f, s in ex.map(_build, units):
            print(unit, f, f'{s} s', flush=True)
    print(len(units), 'bundles in', C.DEPLOY)


if __name__ == '__main__':
    main()

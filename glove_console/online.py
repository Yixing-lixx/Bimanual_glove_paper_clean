"""Frame-by-frame version of the offline pipeline: causal keypoints, feature parts, state, phase posteriors, the
seven policies of bgclean.policy (decision CO1-1) and Direct-LSTM (O1.a, decision CO9-1c).

Every run-time quantity of frame t in bgclean (preprocess.causal_preprocess, features.trial_parts, the history of
features.StateTransform, phases.OnlineHMM.proba) depends only on frames 0..t, so it is updated here one frame at a
time and equals the batch value at the same frame. Stateless steps call the bgclean functions on a one-frame array;
the recursive ones (fill, trailing Hampel, EMA, Savitzky-Golay derivative, slow EMA, running z-score, causal phase,
cross-correlation, lag history, forward filter) keep their state here, with the same arithmetic in the same order.
Direct-LSTM steps its (h, c) state once per frame (bgclean.sequence.Stream), from zero at the trial start.
glove_console/check_online.py compares the two (parts: bit for bit; policies: <= 1e-6, O3; Direct-LSTM: O1.a).

The one look-ahead of the causal path is the leading fill (preprocess.causal_fill): frames before a hand is first
detected take that first detection. Frames are therefore held back until both hands have been detected once and
then processed together; until then a policy returns None.
"""

import numpy as np

from bgclean import features as F
from bgclean import hand as H
from bgclean import preprocess as PP
from bgclean.policy import MODELS, phase_of, predict_state

LSTM = 'Direct-LSTM'

EPS = F.EPS


class DDT:
    """preprocess.sg_smooth (smooth) and preprocess.ddt (call), one sample at a time."""

    def __init__(self):
        self.buf, self.prev = None, None

    def smooth(self, x):
        x = np.asarray(x, np.float64)
        self.buf = [x] * PP.SG_WINDOW if self.buf is None else self.buf[1:] + [x]
        return sum(SG[k] * self.buf[k] for k in range(PP.SG_WINDOW))

    def __call__(self, x):
        s = self.smooth(x)
        d = np.zeros_like(s) if self.prev is None else (s - self.prev) * PP.FPS
        self.prev = s
        return d


SG = PP.sg_coeffs()


class EMATau:
    """preprocess.ema_tau with time constant tau (s)."""

    def __init__(self, tau_s):
        self.a, self.out = 1 - np.exp(-1 / (tau_s * PP.FPS)), None

    def __call__(self, x):
        x = np.asarray(x, np.float64)
        self.out = x.copy() if self.out is None else self.out + self.a * (x - self.out)
        return self.out


class RunningZ:
    """features.running_z: expanding mean and SD (cumulative sums, as np.cumsum); SD floor = 0.2 x median of the
    SDs so far + 1e-8."""

    def __init__(self):
        self.n, self.s1, self.s2, self.sds = 0, np.zeros(1), np.zeros(1), []

    def __call__(self, x):
        x = np.asarray(x, np.float64).reshape(1)
        self.n += 1
        self.s1 = self.s1 + x
        self.s2 = self.s2 + x * x
        m = self.s1 / self.n
        sd = np.sqrt(np.maximum(self.s2 / self.n - m * m, 0))
        self.sds.append(sd[0])
        floor = 0.2 * np.median(np.asarray(self.sds)) + EPS
        return (x - m) / np.maximum(sd, floor)


class Phase:
    """features.causal_phase."""

    def __init__(self):
        self.d, self.zu, self.zd = DDT(), RunningZ(), RunningZ()

    def __call__(self, u):
        return np.arctan2(self.zd(self.d(u)), self.zu(u))


class XCorr:
    """features.causal_xcorr (past `win` frames, lags +-max_lag) at the newest frame."""

    def __init__(self, win=30, max_lag=8):
        self.win, self.max_lag, self.a, self.b, self.t = win, max_lag, [], [], -1

    def __call__(self, a, b):
        self.t += 1
        self.a, self.b = (self.a + [float(a)])[-self.win:], (self.b + [float(b)])[-self.win:]
        t = self.t
        if t < self.max_lag + 5:
            return 0.0, 0.0
        lo = max(0, t - self.win + 1)                                # = first frame kept in self.a / self.b
        A, B = np.asarray(self.a), np.asarray(self.b)
        best, bl = -2.0, 0
        for L in range(-self.max_lag, self.max_lag + 1):
            i0, i1 = max(L, 0), t + 1 - lo + min(L, 0)
            if i1 - i0 < 5:
                continue
            xa, xb = A[i0:i1], B[i0 - L:i1 - L]
            sa, sb = xa.std(), xb.std()
            if sa < EPS or sb < EPS:
                continue
            r = float(((xa - xa.mean()) * (xb - xb.mean())).mean() / (sa * sb))
            if r > best:
                best, bl = r, L
        return (max(best, 0.0) if best > -2 else 0.0), bl / PP.FPS


class Keypoints:
    """preprocess.causal_preprocess (fill -> trailing Hampel 14 + 1 -> EMA 0.5); push() returns the new rows."""

    def __init__(self):
        self.pending, self.seen, self.win, self.last, self.ema = [], np.zeros(2, bool), None, None, None

    def push(self, pix, det):
        """pix (2, 21, 3) pixels of one frame (zeros where a hand is missing), det (2,) its detection indicator."""
        pix = np.asarray(pix, np.float64)
        if self.win is None:
            self.pending.append((pix, det))
            self.seen |= det
            if not self.seen.all():
                return []
            Fl = PP.causal_fill(np.stack([p for p, _ in self.pending]), np.stack([d for _, d in self.pending]))
            P = PP.causal_ema(PP.causal_hampel(Fl))
            flat = Fl.reshape(len(Fl), -1)
            self.win = ([flat[0]] * PP.HAMPEL_TRAIL + list(flat))[-PP.HAMPEL_TRAIL:]
            self.last, self.ema, self.pending = Fl[-1].copy(), P[-1].copy(), None
            return list(P)
        x = pix.copy()
        for h in (0, 1):
            if not det[h]:
                x[h] = self.last[h]
        self.last = x
        flat = x.reshape(-1)
        win = np.stack(self.win + [flat], axis=-1)                   # (D, 15), oldest first
        med = np.median(win, axis=-1)
        mad = 1.4826 * np.median(np.abs(win - med[..., None]), axis=-1)
        out = flat.copy()
        bad = (mad > 0) & (np.abs(flat - med) > PP.HAMPEL_NSIG * mad)
        out[bad] = med[bad]
        self.win = self.win[1:] + [flat]
        self.ema = PP.EMA_ALPHA * out.reshape(x.shape) + (1 - PP.EMA_ALPHA) * self.ema
        return [self.ema]


class Parts:
    """features.trial_parts one frame at a time. width: the image width in pixels, for the LSTM sequence seq_raw of a
    unit whose c hand is the left hand (mirrored, features.mirror_x); None leaves seq_raw out."""

    def __init__(self, c, width=None):
        self.c, self.width = c, width
        self.d = {k: DDT() for k in ('vc', 'va', 'd', 'dd', 'r', 'near', 'sc', 'sa')}
        self.ema_c, self.ema_a = EMATau(1.0), EMATau(1.0)
        self.ph_c, self.ph_a = Phase(), Phase()
        self.xc = XCorr()

    def step(self, P):
        """P (2, 21, 3): causal keypoints of the newest frame. Returns the parts as one-row arrays."""
        P = P[None]
        Pc, Pa = P[:, self.c], P[:, 1 - self.c]
        ang = H.joint_angles(Pc)
        flex = ang.reshape(1, 5, 3).sum(2)
        rel = Pc - Pc[:, :1]
        ell = np.maximum(H.palm_size(Pc), EPS)
        aperture = np.linalg.norm(rel[:, [8, 12, 16, 20]] - rel[:, [4]], axis=-1) / ell[:, None]
        n_c = H.palm_normal(Pc)
        post = np.column_stack([ang, flex, Pc[:, 0, :2], aperture, H.opening(Pc), n_c])

        R = H.hand_frame(Pc)
        w = Pa[:, 0]
        delta = H.plane(w - Pc[:, 0])
        d = np.linalg.norm(delta, axis=1)
        r = np.einsum('tij,tj->ti', R, delta)
        tips = np.linalg.norm(H.plane(w[:, None] - Pc[:, H.TIPS]), axis=-1)
        to_c = H.plane(w - Pc[:, H.PALM].mean(1))
        to_5 = H.plane(w - Pc[:, 5])
        v_c, v_a = H.plane(self.d['vc'](Pc[:, 0])), H.plane(self.d['va'](w))
        nc, na = np.linalg.norm(v_c, axis=1), np.linalg.norm(v_a, axis=1)
        u_c = np.linalg.norm(H.plane(Pc[:, 0] - self.ema_c(Pc[:, 0])), axis=1)
        u_a = np.linalg.norm(H.plane(w - self.ema_a(w)), axis=1)
        dphi = self.ph_c(u_c) - self.ph_a(u_a)
        peak, lag = self.xc(nc[0], na[0])
        dd = self.d['d'](d)
        rel_raw = np.column_stack([d, r, tips, np.linalg.norm(to_c, axis=1), dd, self.d['r'](r),
                                   self.d['near'](tips.min(1)), self.d['dd'](dd)])
        rel_free = np.column_stack([(n_c * H.unit(to_c)).sum(1), (H.unit(Pc[:, 8] - Pc[:, 5]) * H.unit(to_5)).sum(1),
                                    np.sin(dphi), np.cos(dphi), [peak], [lag]])
        return {'post': post, 'rel_raw': rel_raw, 'rel_free': rel_free, 'dot': (v_c * v_a).sum(1), 'nc': nc, 'na': na,
                'a_wrist': w[:, :2].copy(), 'hand_len': H.hand_length(Pc), 'seq_raw': self.seq(P)}

    def seq(self, P):
        """features.sequence_raw of the newest frame (on the mirrored keypoints when c is the left hand)."""
        if self.width is None:
            return np.zeros((1, 0))
        M = F.mirror_x(P, self.width) if self.c == 0 else P
        Mc, w = M[:, self.c], M[:, 1 - self.c, 0]
        rel = Mc[:, 1:] - Mc[:, :1]
        return np.hstack([np.einsum('tij,tkj->tki', H.hand_frame(Mc), rel).reshape(1, -1), Mc[:, 0, :2], w[:, :2],
                          H.plane(self.d['sc'](Mc[:, 0]))[:, :2], H.plane(self.d['sa'](w))[:, :2]])


class History:
    """features.history(x, (0, 3, 6), (1.0,)) at the newest frame."""

    def __init__(self, lags=F.LAGS, taus=F.EMA_TAUS):
        self.lags, self.rows, self.emas = lags, [], [EMATau(t) for t in taus]

    def __call__(self, b):
        self.rows.append(b)
        t = len(self.rows) - 1
        return np.hstack([self.rows[max(t - L, 0)] for L in self.lags] + [e(b) for e in self.emas])


class Gate:
    """phases.OnlineHMM.proba at the newest frame (its forward step), reset at the trial start."""

    def __init__(self, hmm):
        self.g, self.prev = hmm, None

    def __call__(self, z):
        self.prev = self.g.forward(self.prev, self.g.log_emission(z)[0])
        return np.exp(self.prev)[None]


class Policy:
    """One trial of a deployment bundle (glove_console/deploy.py) and one of its models: the seven of
    bgclean.policy.MODELS, or Direct-LSTM if the bundle has it (bundle['lstm'], bgclean.sequence.fit_unit).

    step(raw) takes one frame of landmarks in the S1 layout ((2, 21, 3), image-normalised, mirrored frame, slot 0 =
    left hand, zeros = not detected) and returns {'y': prediction of y at that frame, 'post': phase posterior or
    None} or None while frames are held back. Pixels use the bundle's training resolution (`wh`, or the trial's own
    for the offline check), so a camera only needs the same aspect ratio. Of the a hand only the wrist p0 (x, y) is
    read (features.trial_parts: every a-hand feature is built from w = Pa[:, 0] in the image plane); this is what lets
    the console give it the colour-patch wrist instead (glove_console/wrist.py)."""

    def __init__(self, bundle, method, wh=None, lstm_models=None):
        if method not in MODELS and method != LSTM:
            raise ValueError(f'unknown method {method}')
        if method == LSTM and not bundle.get('lstm'):
            raise ValueError(f'this model has no {LSTM}')
        self.b, self.method = bundle, method
        self.fit = bundle['fit']
        self.c = int(bundle['info']['c_slot'])
        self.wh = tuple(wh or bundle['info']['wh'])
        self.kp, self.hist = Keypoints(), History()
        self.parts = Parts(self.c, self.wh[0] if method == LSTM else None)
        self.phase = phase_of(method)
        self.gate = Gate(self.fit['ph'].gate[self.phase]) if self.phase else None
        self.lstm = None
        if method == LSTM:
            from bgclean.sequence import Stream
            self.lstm = Stream(bundle['lstm'], lstm_models)             # lstm_models: CPU models already built
        self.n = 0

    def step(self, raw, predict=True):
        """Prediction for the newest frame. Every frame updates the state (keypoint filters, parts, history, phase
        filter); only the newest is predicted: of the frames released together after the hold-back, the last one,
        and none at all when predict is False (a newer frame is already waiting; the console then keeps its last
        command). Nothing in the state depends on a prediction, so the newest prediction is unchanged."""
        raw = np.asarray(raw)
        det = PP.detection(raw[None])[0]
        pix = PP.to_pixels(raw[None], *self.wh)[0]
        out = None
        rows = self.kp.push(pix, det)
        for i, P in enumerate(rows):
            out = self._frame(P, predict and i == len(rows) - 1)
            self.n += 1
        return out

    def _frame(self, P, predict=True):
        parts = self.parts.step(P)
        if self.lstm is not None:                                     # (h, c) steps on every frame
            y = self.lstm.step(parts['seq_raw'][0])
            return {'y': y, 'post': None} if predict else None
        base = self.fit['st'].base(parts)
        x = self.hist(base['b'])
        gam, post = {}, None
        if self.phase:
            post = self.gate(base['z_rel'])
            gam[self.phase] = post
        if not predict:
            return None
        y = predict_state(self.fit, x, gam, (self.method,))[self.method]
        return {'y': float(np.ravel(y)[0]), 'post': None if post is None else post[0]}


class StateTrace:
    """For checks: the per-frame parts, state x and z_rel of a whole trial, as Policy computes them."""

    def __init__(self, c, wh, st=None):
        self.kp, self.parts, self.hist, self.wh, self.st = Keypoints(), Parts(c, int(wh[0])), History(), tuple(wh), st
        self.rows = []

    def step(self, raw):
        raw = np.asarray(raw)
        for P in self.kp.push(PP.to_pixels(raw[None], *self.wh)[0], PP.detection(raw[None])[0]):
            parts = self.parts.step(P)
            row = {'P': P, 'parts': parts}
            if self.st is not None:
                base = self.st.base(parts)
                row.update(z_rel=base['z_rel'], x=self.hist(base['b']))
            self.rows.append(row)

"""The a hand's wrist from coloured patches, as input to the policies (copied from the old console, CO1-1).

The policies read a single thing of the a hand: its wrist p0 (x, y) (online.Parts, bgclean.features.trial_parts: every
a-hand feature is built from w = Pa[:, 0], in the image plane). With the console's a_wrist = 'colour', p0 comes
from coloured patches worn at the wrist instead of from MediaPipe. A model trained on bare hands (MediaPipe p0)
can then run while the a hand wears the glove, which MediaPipe often misses or misreads.

Colours, picked on a frozen frame, one box per patch. A colour is a circular hue band with saturation and
brightness floors (Colour.bounds); a frame is matched per colour on the mirrored frame resized by `scale` (HSV mask,
open 3 × 3 + close 5 × 5, connected blobs of at least `min_area` full-resolution px).

The console picks with pick_colour (D31): the hue band is the 2–98 % hue spread of the box's more saturated half
(+ margin dh), so skin or cloth caught at the box's edge does not widen it; the saturation floor is chosen against
the rest of the frozen frame: from the old rule (5 % of the box − 40) it is raised until the largest blob outside
the box is under 0.3 × the patch's blob, so skin, lips and cloth of similar hue fall out (a red ball on the lab PC:
skin S 74–119 against the ball's 165, the old floor 57–88 matched the hand, forearm and lips, 2026-11-26). The
patch's area is kept. Margins ds / dv then shift these floors (0 = as picked, + wider, − narrower). Colours of the
older rule (color_live.py, which imports Colour.pick, detect and MARGINS from here, and older colour files) keep
their floors: the console converts them on loading (_to_floors), the floors unchanged.

Tracking (ColourWrist.find, D31): one blob per frame, never a mean of colours. Of the blobs of every colour (none
over 6 × the patch's picked area), the one nearest the last patch position within a gate that widens while it is
lost (GATE_PX + GATE_PX_S × time since); lost for over LOST_S, or never found, the largest blob.

Wrist estimate w = patch + offset (image-normalised). Models trained on the console's own bare-hand trials worn
with the patches (glove_console/deploy.py, a_input 'colour') are trained on this same input: the offset is then the
median of p0 − patch over those trials (patch_offset) and is stored with the model, and compose() rebuilds the
policy input of each recorded trial exactly as the console builds it live. The control page never calibrates the
offset (D32): a colour model's own offset is used (in another session, the median over its sessions); a model
trained on MediaPipe's p0 (p1–p10, or sessions without patches) gets offset 0.

Policy input (WristInput), in the paper layout (2, 21, 3), image-normalised, mirrored frame:
  slot c      the MediaPipe hand that is not the a hand;
  slot 1 − c  w in all 21 points (z 0; only p0 x, y is read), or zeros when no patch was found, so the causal
              fill holds the last wrist, as for an undetected hand in training.
Which MediaPipe hand is the a hand, in frames with a patch: of two, the one whose p0 is nearer w; a single hand is
the a hand if its p0 is nearer w than the last c wrist (no c wrist yet: within NEAR hand lengths ||p9 − p0|| of w).
In frames without a patch MediaPipe's slots (after the anatomical assignment) are kept, as in the training data, so
with a bare a hand the policy input differs from MediaPipe's only by w − p0 (check_online colour). Falling back on
the last w instead would take the c hand for the a hand whenever it passes where the a wrist was last seen, e.g.
while handing an object over and covering the patch.
"""

import json
import threading
import time

import cv2
import numpy as np

MAX_COLOURS = 6
K_OPEN, K_CLOSE = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
MARGINS = {'dh': 8, 'ds': 40, 'dv': 50}                               # hue (OpenCV units, 0..179), S and V margins
CONSOLE_MARGINS = {'dh': 8, 'ds': 0, 'dv': 0}                         # with picked floors: 0 = the floors as picked
OUTSIDE_MAX = 0.3           # pick: largest blob outside the box < this × the patch's blob
MAX_AREA = 6.0              # tracking: blobs over this × the picked patch area are not the patch
GATE_PX, GATE_PX_S, LOST_S = 120.0, 900.0, 1.0                        # tracking gate: px + px/s lost; re-acquire
NEAR = 0.5                                                            # hand lengths, see WristInput
CALIB_S = 5.0                                                         # offset calibration (legacy page only)
CALIB_MIN = 30                                                        # frames needed in it (legacy page only)
FONT, AA = cv2.FONT_HERSHEY_SIMPLEX, cv2.LINE_AA


# ---------------------------------------------------------------------------------------------------------------
# colours (shared with requests/glove_wrist/W02/color_live.py)
# ---------------------------------------------------------------------------------------------------------------

class Colour:
    """One picked colour: a circular hue band and saturation / brightness floors."""

    def __init__(self, d):
        self.d = d
        self.bgr = tuple(int(v) for v in d['bgr'])

    @classmethod
    def pick(cls, px):
        """From the HSV pixels (N, 3) of a picked box."""
        h, s, v = (px[:, k].astype(float) for k in range(3))
        ang = h * np.pi / 90
        c = float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2 % 180)
        dev = (h - c + 90) % 180 - 90
        med = np.uint8([[[round(c) % 180, np.median(s), np.median(v)]]])
        return cls({'h': round(c, 2), 'lo': float(np.percentile(dev, 2)), 'hi': float(np.percentile(dev, 98)),
                    's5': float(np.percentile(s, 5)), 'v5': float(np.percentile(v, 5)),
                    's_med': float(np.median(s)), 'v_med': float(np.median(v)),
                    'bgr': [int(x) for x in cv2.cvtColor(med, cv2.COLOR_HSV2BGR)[0, 0]]})

    def bounds(self, m):
        d = self.d
        a, b = d['h'] + d['lo'] - m['dh'], d['h'] + d['hi'] + m['dh']
        if 's_min' in d:                                              # floors picked against the frame (pick_colour)
            return a, b, int(np.clip(d['s_min'] - m['ds'], 0, 255)), int(np.clip(d['v_min'] - m['dv'], 0, 255))
        s = max(30 if d['s_med'] >= 60 else 0, d['s5'] - m['ds'])     # a real colour never goes down to grey
        v = max(20, d['v5'] - m['dv'])
        return a, b, int(s), int(v)

    @property
    def max_area(self):
        """Largest blob that can be this patch (full-resolution px), or None (older colours: no limit)."""
        return MAX_AREA * self.d['area'] if self.d.get('area') else None

    def mask(self, hsv, m):
        a, b, s, v = self.bounds(m)
        if b - a >= 179:
            return cv2.inRange(hsv, np.uint8([0, s, v]), np.uint8([179, 255, 255]))
        a, b = int(np.floor(a)) % 180, int(np.ceil(b)) % 180
        if a <= b:
            return cv2.inRange(hsv, np.uint8([a, s, v]), np.uint8([b, 255, 255]))
        return (cv2.inRange(hsv, np.uint8([a, s, v]), np.uint8([179, 255, 255]))
                | cv2.inRange(hsv, np.uint8([0, s, v]), np.uint8([b, 255, 255])))

    def label(self, m):
        a, b, s, v = self.bounds(m)
        hue = 'any' if b - a >= 179 else f'{int(np.floor(a)) % 180}-{int(np.ceil(b)) % 180}'
        return f'H {hue}  S>={s}  V>={v}'


def clean(mask):
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, K_OPEN), cv2.MORPH_CLOSE, K_CLOSE)


def blob(mask, min_area):
    """((x, y, area) of the largest cleaned blob or None, the cleaned mask)."""
    mask = clean(mask)
    n, _, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None, mask
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[j, cv2.CC_STAT_AREA] < min_area:
        return None, mask
    return (float(cen[j, 0]), float(cen[j, 1]), int(st[j, cv2.CC_STAT_AREA])), mask


def to_hsv(bgr, scale):
    if scale != 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def detect(hsv, colour, m, min_area, scale):
    """Blob of one colour on the (scaled) HSV frame; (x, y, area) in full-resolution pixels, and the scaled mask."""
    det, mk = blob(colour.mask(hsv, m), max(1, round(min_area * scale * scale)))
    if det is not None:
        det = ((det[0] + 0.5) / scale - 0.5, (det[1] + 0.5) / scale - 0.5, round(det[2] / scale / scale))
    return det, mk


def pick_colour(px, hsv_s, box_s, dh, min_area, scale):
    """A colour picked against the frozen frame (see the module docstring). px: HSV pixels (N, 3) of the box at full
    resolution; hsv_s: the frozen frame's HSV resized by scale; box_s: the box on it (x0, y0, x1, y1).
    Returns (Colour, ok): ok False when nothing else in view could be told apart (the closest floor is kept)."""
    s_all = px[:, 1].astype(float)
    core = px[s_all >= np.median(s_all)]                              # the patch, not the edge the box caught
    c = Colour.pick(core)
    d = dict(c.d)
    S, V = hsv_s[..., 1], hsv_s[..., 2]
    base = (c.mask(hsv_s, {'dh': dh, 'ds': 255, 'dv': 255}) > 0)      # hue band (grey excluded)
    v_min = max(20.0, float(np.percentile(core[:, 2], 5)) - 50)
    base &= V >= v_min
    s_lo = max(30.0 if d['s_med'] >= 60 else 0.0, float(np.percentile(core[:, 1], 5)) - 40)  # the older rule
    s_hi = max(s_lo, float(np.percentile(core[:, 1], 25)))            # never cut more than ~1/4 of the patch
    x0, y0, x1, y1 = box_s
    inbox = np.zeros(S.shape, bool)
    inbox[y0:y1, x0:x1] = True
    spill_max = max(inbox.sum(), 0.01 * S.size)                       # the patch may reach this far past the box
    min_s = max(1, round(min_area * scale * scale))
    best = None                                                       # (score, s, patch area); score < 1: fine
    for s in np.arange(int(s_lo), int(s_hi) + 1, 2):
        n, lbl, st, _ = cv2.connectedComponentsWithStats(clean(((base & (S >= s)) * 255).astype(np.uint8)), 8)
        if n <= 1:
            break
        ov = np.bincount(lbl[inbox], minlength=n)
        ov[0] = 0
        j = int(np.argmax(ov))                                        # the patch: the blob mostly in the box
        area = st[j, cv2.CC_STAT_AREA] if ov[j] else 0
        if area < min_s:
            break
        others = np.delete(st[1:, cv2.CC_STAT_AREA], j - 1)
        score = max((others.max() if len(others) else 0) / area / OUTSIDE_MAX, (area - ov[j]) / spill_max)
        if best is None or score < best[0]:
            best = (score, float(s), float(area))
        if score < 1:
            break
    score, s, area = best or (np.inf, s_lo, 0.0)
    d.update(s_min=s, v_min=v_min, area=area / scale / scale if area else None, conflict=bool(score >= 1))
    return Colour(d), score < 1


def _to_floors(d, m):
    """An older colour (floors from the 5th percentile − margins m) with the same floors written out."""
    if 's_min' in d:
        return d
    _, _, s, v = Colour(d).bounds(m)
    return {**d, 's_min': float(s), 'v_min': float(v)}


def full(mask, shape):
    return cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def dim(img, mask):
    img[mask == 0] //= 4
    return img


# ---------------------------------------------------------------------------------------------------------------
# console state: colours, picking, detection
# ---------------------------------------------------------------------------------------------------------------

class ColourWrist:
    """Colours, margins and the frozen picking frame. find() runs on the camera thread, the rest on API calls."""

    def __init__(self, scale=0.5, min_area=30):
        self.lock = threading.Lock()
        self.colours, self.picks, self.m = [], [], dict(CONSOLE_MARGINS)
        self.scale, self.min_area, self.view = scale, min_area, False
        self.frozen = self.frozen_hsv = self.frozen_hsv_s = None
        self.last = None                                              # ((x, y) px, perf_counter) of the last patch
        self._info = (None, None)

    @property
    def ready(self):
        """Colours set and not picking: find() runs."""
        return bool(self.colours) and self.frozen is None

    def config(self):
        with self.lock:
            return {'colours': [c.d for c in self.colours], 'bounds': [c.label(self.m) for c in self.colours],
                    'margins': dict(self.m), 'min_area': self.min_area, 'scale': self.scale}

    # ---- picking ----------------------------------------------------------------------------------------------
    def freeze(self, img):
        """img: the mirrored frame (BGR), as MediaPipe saw it."""
        with self.lock:
            self.frozen = img.copy()
            self.frozen_hsv = cv2.cvtColor(self.frozen, cv2.COLOR_BGR2HSV)
            self.frozen_hsv_s = to_hsv(self.frozen, self.scale)
            self.picks = [None] * len(self.colours)

    def unfreeze(self):
        with self.lock:
            self.frozen = self.frozen_hsv = self.frozen_hsv_s = None
            self.last = None

    def pick(self, box):
        """box: (x0, y0, x1, y1) on the frozen frame, image-normalised; a box under 4 px is a click (11 × 11 px)."""
        with self.lock:
            if self.frozen is None:
                raise RuntimeError('先冻结画面再取色')
            if len(self.colours) >= MAX_COLOURS:
                raise RuntimeError(f'最多 {MAX_COLOURS} 种颜色')
            H, W = self.frozen.shape[:2]
            x0, x1 = sorted((float(box[0]) * W, float(box[2]) * W))
            y0, y1 = sorted((float(box[1]) * H, float(box[3]) * H))
            if x1 - x0 < 4 and y1 - y0 < 4:
                cx, cy = round((x0 + x1) / 2), round((y0 + y1) / 2)
                x0, y0, x1, y1 = cx - 5, cy - 5, cx + 6, cy + 6
            x0, y0 = max(0, int(round(x0))), max(0, int(round(y0)))
            x1, y1 = min(W, int(round(x1))), min(H, int(round(y1)))
            px = self.frozen_hsv[y0:y1, x0:x1].reshape(-1, 3)
            if len(px) < 9:
                raise RuntimeError('选框太小')
            sc, Hs, Ws = self.scale, *self.frozen_hsv_s.shape[:2]
            box_s = (int(x0 * sc), int(y0 * sc), min(Ws, max(int(x0 * sc) + 1, int(np.ceil(x1 * sc)))),
                     min(Hs, max(int(y0 * sc) + 1, int(np.ceil(y1 * sc)))))
            c, ok = pick_colour(px, self.frozen_hsv_s, box_s, self.m['dh'], self.min_area, sc)
            self.colours.append(c)
            self.picks.append((x0, y0, x1, y1))
            self.last = None
            return (f'#{len(self.colours) - 1}: {c.label(self.m)}（S 中位 {c.d["s_med"]:.0f}，V 中位 {c.d["v_med"]:.0f}）'
                    + ('' if ok else '。画面别处有相近的颜色，分不干净：拿开那样东西重新取色，或换一种颜色的标记'))

    def undo(self):
        with self.lock:
            if self.colours:
                self.colours.pop()
                self.picks.pop()
            self.last = None

    def clear(self):
        with self.lock:
            self.colours, self.picks, self.last = [], [], None

    def set(self, dh=None, ds=None, dv=None, min_area=None, view=None):
        """dh widens the hue band (0–90); ds / dv shift the S / V floors (+ wider, − narrower)."""
        with self.lock:
            for k, v in (('dh', dh), ('ds', ds), ('dv', dv)):
                if v is not None:
                    self.m[k] = int(np.clip(int(v), 0, 90)) if k == 'dh' else int(np.clip(int(v), -255, 255))
            if min_area is not None:
                self.min_area = int(max(1, int(min_area)))
            if view is not None:
                self.view = bool(view)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            d = {'colours': [c.d for c in self.colours], 'margins': self.m, 'min_area': self.min_area}
        path.write_text(json.dumps(d, indent=1))

    def load(self, path):
        return self.load_config(json.loads(path.read_text()))

    def load_config(self, d):
        """From a saved colour set or the 'a_wrist' block of a trial's meta.json (colours, margins, min_area). Older
        colours get their floors written out (unchanged) and the S / V margins start from 0 (_to_floors)."""
        old = any('s_min' not in c for c in d['colours'])
        m = {**(MARGINS if old else CONSOLE_MARGINS), **d.get('margins', {})}
        with self.lock:
            self.colours = [Colour(_to_floors(c, m)) for c in d['colours']]
            self.picks = [None] * len(self.colours)
            self.m = {**m, 'ds': 0, 'dv': 0} if old else m
            self.min_area = int(d.get('min_area', self.min_area))
            self.last = None
        return len(self.colours)

    def info(self):
        """Per colour on the frozen frame: (largest blob in its box? or None without a box, % of the frame matched
        outside the box); and the union of the cleaned masks (full size). Cached until anything changes."""
        with self.lock:
            frozen, colours, picks, m, min_area = self.frozen, list(self.colours), list(self.picks), dict(self.m), self.min_area
        if frozen is None:
            return [], None
        key = (len(colours), tuple(m.values()), min_area, id(frozen))
        if self._info[0] != key:
            sc = self.scale
            hsv = to_hsv(frozen, sc)
            rows, union = [], np.zeros(hsv.shape[:2], np.uint8)
            for c, box in zip(colours, picks):
                det, mk = detect(hsv, c, m, min_area, sc)
                union |= mk
                out = mk.copy()
                inside = None
                if box is not None:
                    x0, y0, x1, y1 = box
                    out[int(y0 * sc):int(np.ceil(y1 * sc)), int(x0 * sc):int(np.ceil(x1 * sc))] = 0
                    inside = det is not None and x0 <= det[0] < x1 and y0 <= det[1] < y1
                rows.append((inside, 100 * np.count_nonzero(out) / out.size))
            self._info = (key, (rows, full(union, frozen.shape)))
        return self._info[1]

    def describe(self):
        """Colours for the console page, with the checks of the picking screen while frozen."""
        with self.lock:
            colours, m = list(self.colours), dict(self.m)
        rows = self.info()[0]
        out = []
        for i, c in enumerate(colours):
            inside, elsewhere = rows[i] if i < len(rows) else (None, None)
            warn = []
            if inside is False:
                warn.append('最大色块不在框内')
            if elsewhere is not None and elsewhere > 0.2:
                warn.append('画面其他处也匹配')
            if c.d['s_med'] < 60:
                warn.append('饱和度低（灰 / 白 / 黑不可靠）')
            if c.d.get('conflict'):
                warn.append('取色时画面别处有相近的颜色，分不干净')
            out.append({'label': c.label(m), 'rgb': '#%02x%02x%02x' % c.bgr[::-1], 'inside': inside,
                        'elsewhere': elsewhere, 'warn': warn})
        return out

    def render_frozen(self):
        """The frozen frame with the picked boxes (and the masks dimmed in when `view`), or None."""
        with self.lock:
            if self.frozen is None:
                return None
            img = self.frozen.copy()
            colours, picks, view = list(self.colours), list(self.picks), self.view
        union = self.info()[1]
        if view and union is not None and colours:
            dim(img, union)
        for i, (c, box) in enumerate(zip(colours, picks)):
            if box is None:
                continue
            cv2.rectangle(img, box[:2], box[2:], (0, 0, 0), 3)
            cv2.rectangle(img, box[:2], box[2:], c.bgr, 1)
            cv2.putText(img, str(i), (box[0], box[1] - 4), FONT, 0.7, (0, 0, 0), 3, AA)
            cv2.putText(img, str(i), (box[0], box[1] - 4), FONT, 0.7, (255, 255, 255), 1, AA)
        return img

    # ---- tracking ---------------------------------------------------------------------------------------------
    @staticmethod
    def _choose(blobs, last, now):
        """The blob nearest the last patch within the gate; lost too long (or never found): the largest."""
        if not blobs:
            return None
        if last is not None and now - last[1] <= LOST_S:
            gate = GATE_PX + GATE_PX_S * (now - last[1])
            dist = [np.hypot(b[0] - last[0][0], b[1] - last[0][1]) for b in blobs]
            i = int(np.argmin(dist))
            return blobs[i] if dist[i] <= gate else None
        return max(blobs, key=lambda b: b[2])

    def find(self, img):
        """img: mirrored frame (BGR). None while not ready; else {'patch': (x, y) px of the one blob taken as the
        patch, or None, 'dets': per colour its chosen blob (x, y, area) or None, 'colours', 'n' colours found, 'ms',
        'union': scaled mask (only when `view`)}. No mean over colours (D31)."""
        with self.lock:
            if not self.colours or self.frozen is not None:
                return None
            colours, m, min_area, view, sc = list(self.colours), dict(self.m), self.min_area, self.view, self.scale
            last = self.last
        t0 = time.perf_counter()
        hsv = to_hsv(img, sc)
        union = np.zeros(hsv.shape[:2], np.uint8) if view else None
        min_s = max(1, round(min_area * sc * sc))
        dets, cands = [], []
        for c in colours:
            mk = clean(c.mask(hsv, m))
            if view:
                union |= mk
            n, _, st, cen = cv2.connectedComponentsWithStats(mk, connectivity=8)
            amax = c.max_area
            blobs = []
            for j in range(1, n):
                area = st[j, cv2.CC_STAT_AREA] / sc / sc
                if st[j, cv2.CC_STAT_AREA] >= min_s and (amax is None or area <= amax):
                    blobs.append(((cen[j, 0] + 0.5) / sc - 0.5, (cen[j, 1] + 0.5) / sc - 0.5, round(area)))
            dets.append(self._choose(blobs, last, t0))
            cands += blobs
        best = self._choose(cands, last, t0)
        if best is not None:
            with self.lock:
                self.last = ((best[0], best[1]), t0)
        return {'patch': None if best is None else np.array(best[:2], float), 'dets': dets, 'colours': colours,
                'n': sum(d is not None for d in dets), 'ms': 1000 * (time.perf_counter() - t0), 'union': union}


def draw(img, res, w=None, p0=None):
    """Found colours (small rings), the patch (red ring), the wrist estimate w (cross) and, when MediaPipe also
    found the a hand, a line from w to its p0; all in full-resolution px of the mirrored frame, drawn in place."""
    if res is None:
        return img
    for i, (c, d) in enumerate(zip(res['colours'], res['dets'])):
        if d is not None:
            p = (int(d[0]), int(d[1]))
            cv2.circle(img, p, 9, (0, 0, 0), 4, AA)
            cv2.circle(img, p, 9, c.bgr, 2, AA)
    if res['patch'] is not None:
        cv2.circle(img, tuple(int(v) for v in res['patch']), 15, (0, 0, 230), 3, AA)
    if w is not None:
        pw = tuple(int(v) for v in w)
        cv2.drawMarker(img, pw, (0, 0, 0), cv2.MARKER_CROSS, 30, 5, AA)
        cv2.drawMarker(img, pw, (40, 140, 255), cv2.MARKER_CROSS, 30, 2, AA)
        if p0 is not None:
            cv2.line(img, pw, tuple(int(v) for v in p0), (255, 255, 255), 1, AA)
    return img


# ---------------------------------------------------------------------------------------------------------------
# policy input
# ---------------------------------------------------------------------------------------------------------------

class WristInput:
    """Per frame: (policy input (2, 21, 3), MediaPipe c hand (21, 3) or None, MediaPipe a hand (21, 3) or None).
    See the module docstring for the rules; remembers the last c wrist (px)."""

    def __init__(self):
        self.c, self.last_c = None, None

    def reset(self):
        self.last_c = None

    def __call__(self, raw, w, wh, c):
        """raw (2, 21, 3): MediaPipe after the continuity correction; w: wrist estimate (px) or None; wh = (W, H)."""
        if c != self.c:
            self.c = c
            self.reset()
        sc = np.asarray(wh, float)
        hands = [raw[s] for s in (0, 1) if raw[s].any()]
        a_mp = c_mp = None
        if w is None or not hands:
            c_mp = raw[c] if raw[c].any() else None
            a_mp = raw[1 - c] if raw[1 - c].any() else None
        else:
            w = np.asarray(w, float)
            d = [np.linalg.norm(h[0, :2] * sc - w) for h in hands]
            if len(hands) == 2:
                i = int(np.argmin(d))
                a_mp, c_mp = hands[i], hands[1 - i]
            else:
                h = hands[0]
                if self.last_c is not None:
                    is_a = d[0] < np.linalg.norm(h[0, :2] * sc - self.last_c)
                else:
                    is_a = d[0] < NEAR * np.linalg.norm((h[9, :2] - h[0, :2]) * sc)
                a_mp, c_mp = (h, None) if is_a else (None, h)
        out = np.zeros((2, 21, 3), np.float32)
        if c_mp is not None:
            out[c] = c_mp
            self.last_c = c_mp[0, :2] * sc
        if w is not None:
            out[1 - c, :, :2] = np.asarray(w, float) / sc
        return out, c_mp, a_mp


def locked_input(detections, w, wh, c):
    """Assign the sole candidate outside the assisted-wrist exclusion zone to c."""
    raw = np.zeros((2, 21, 3), np.float32)
    policy = np.zeros_like(raw)
    if w is None:
        return raw, policy
    scale = np.asarray(wh, float)
    policy[1 - c, :, :2] = w / scale
    eligible = []
    for candidate in detections:
        wrist = candidate[0, :2] * scale
        length = np.linalg.norm(candidate[9, :2] * scale - wrist)
        if length > 0 and np.linalg.norm(wrist - w) > NEAR * length:
            eligible.append(candidate)
    if len(eligible) == 1:
        raw[c] = policy[c] = eligible[0]
    return raw, policy


def compose(raw, patch, offset, wh, c, lock_c_hand=False):
    """Policy input of a recorded trial with the colour wrist, = what the console gives the policy live with
    a_wrist 'colour' and this offset (the console resets its WristInput at the trial's first frame).
    raw (T, 2, 21, 3) landmarks.npy; patch (T, 2) patch.npy (px of the mirrored frame, NaN where not found);
    offset (dx, dy) image-normalised."""
    wi, off = WristInput(), np.asarray(offset, float) * np.asarray(wh, float)
    out = np.empty((len(raw), 2, 21, 3), np.float32)
    for t in range(len(raw)):
        w = None if np.isnan(patch[t]).any() else patch[t] + off
        out[t] = locked_input(raw[t], w, wh, c)[1] if lock_c_hand else wi(raw[t], w, wh, c)[0]
    return out


def patch_offset(raws, patches, whs, c):
    """Offset of bare-hand trials worn with the patches: median over their frames of MediaPipe's a-hand p0 − patch
    (image-normalised; frames with both). Returns ((dx, dy), number of frames)."""
    d = []
    for raw, patch, wh in zip(raws, patches, whs):
        ok = raw[:, 1 - c].reshape(len(raw), -1).any(1) & ~np.isnan(patch).any(1)
        d.append(raw[ok, 1 - c, 0, :2] - patch[ok] / np.asarray(wh, float))
    d = np.vstack(d) if d else np.zeros((0, 2))
    if not len(d):
        return None, 0
    return (float(np.median(d[:, 0])), float(np.median(d[:, 1]))), len(d)

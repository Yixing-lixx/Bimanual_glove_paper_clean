'use strict';
/* Shared front-end code of the three pages (collect, train, control): io, small helpers, the camera and colour
   cards, the colour picking on the video, the log, and a static x–y plot. Each page has its own script. */

const $ = (id) => document.getElementById(id);
window.addEventListener('error', (e) => toast(`页面脚本出错：${e.message}（${(e.filename || '').split('/').pop()}:${e.lineno}）`, 15000));
window.addEventListener('unhandledrejection', (e) => toast(`页面脚本出错：${e.reason}`, 15000));
const MODE = { idle: '空闲', countdown: '倒计时', trial: '运行中', test: '测试中', ending: '结束中', estop: '急停' };
const PAGES = { collect: ['① 采集', 8765], train: ['② 训练', 8766], control: ['③ 控制', 8767] };

/* ------------------------------------------------------------------ io */

async function api(name, body = {}) {
  try {
    const r = await fetch('/api/' + name, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!j.ok) toast(j.error);
    return j;
  } catch (e) {
    toast('无法连接页面后台：' + e);
    return { ok: false };
  }
}

async function getJSON(name, params = {}) {
  const q = new URLSearchParams(params).toString();
  try {
    const r = await fetch(`/api/${name}${q ? '?' + q : ''}`);
    const j = await r.json();
    if (!r.ok) { toast(j.error || `${name}: ${r.status}`); return null; }
    return j;
  } catch (e) {
    toast('无法连接页面后台：' + e);
    return null;
  }
}

let toastTimer = null;
function toast(msg, ms = 6000) {
  const t = $('toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}

const fmt = (v, d = 2, unit = '') => (v === null || v === undefined || Number.isNaN(v)) ? '—' : `${Number(v).toFixed(d)}${unit}`;
const pct = (v) => (v === null || v === undefined) ? '—' : `${Math.round(v * 100)}%`;
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const li = (cls, html) => `<li class="${cls}">${html}</li>`;
const handName = (h) => (h === 'L' ? '左手' : '右手');

function setSeg(id, v) {
  for (const b of $(id).querySelectorAll('button')) b.classList.toggle('on', b.dataset.v === String(v));
}

function bindSeg(id, onPick) {
  $(id).addEventListener('click', (ev) => {
    const b = ev.target.closest('button');
    if (!b || b.disabled) return;
    setSeg(id, b.dataset.v);
    onPick(b.dataset.v);
  });
}

function chip(id, cls, text) {
  const el = $(id);
  el.className = 'chip ' + cls;
  el.lastChild.textContent = text;
}

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function navBar(current) {
  $('nav').innerHTML = Object.entries(PAGES).map(([k, [name, port]]) => k === current
    ? `<a class="on" href="/">${name}</a>`
    : `<a href="http://127.0.0.1:${port}/" target="_blank" title="需要先运行 python -m glove_console.${k}">${name}</a>`).join('');
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* Page.alive turns false when the page's program was restarted under this tab ('boot' changed): the tab then
   stops its stream, heartbeat and video, so an old tab neither counts as open nor keeps a trial alive. */
const Page = { alive: true, boot: null };

function connectEvents(onState, onError) {
  const es = new EventSource('/events');                           // reconnects by itself after a hiccup
  es.onmessage = (ev) => {
    const st = JSON.parse(ev.data);
    if (Page.boot === null) Page.boot = st.boot;
    else if (st.boot !== Page.boot) {
      es.close();
      Page.alive = false;
      const b = $('banner');
      b.className = 'banner'; b.hidden = false;
      b.innerHTML = '页面程序已重新启动，这个标签页已过期。<button id="btn-reload">刷新本页</button>';
      $('btn-reload').onclick = () => location.reload();
      return;
    }
    onState(st);
  };
  es.onerror = () => onError && onError();
}

function startHeartbeat() {
  setInterval(() => { if (Page.alive) fetch('/api/heartbeat', { method: 'POST', body: '{}' }).catch(() => {}); }, 500);
}

let logAfter = 0;
function renderLogs(logs) {
  const log = $('log');
  if (!log || !logs) return;
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
  for (const [seq, t, msg] of logs) {
    if (seq <= logAfter) continue;
    logAfter = seq;
    const d = document.createElement('div');
    if (/E-STOP|error|失败|断开|超过|无法|打不开|出错/.test(msg)) d.className = 'e';
    else if (/safety|STANDALONE|WARNING|不用于/.test(msg)) d.className = 'w';
    d.textContent = `${t}  ${msg}`;
    log.appendChild(d);
  }
  while (log.children.length > 500) log.removeChild(log.firstChild);
  if (atBottom) log.scrollTop = log.scrollHeight;
}

/* ------------------------------------------------------------------ camera (collect, control)
   The page's program opens the camera by itself and keeps it open while the page is open (console.py camera
   keeper); the page only offers a menu to switch to another camera. */

const camLabel = (v) => /^\d+$/.test(v) ? `摄像头 ${v}` : `视频 ${String(v).split(/[\\/]/).pop()}`;

const Camera = {
  key: null,
  switching: false,
  bind() {
    $('cam-select').addEventListener('change', async () => {
      const sel = $('cam-select'), v = sel.value;
      Camera.key = null;                                             // rebuild with the state that follows
      sel.blur();
      if (v === '__probe') { await api('camera_probe'); return; }
      Camera.switching = true;
      await api('camera_select', { camera: v });
      Camera.switching = false;
    });
    /* the experimenter's band (console.py band_x_min: original-image x, null = off) */
    const band = () => api('params', { band_x_min: $('band-on').checked ? Number($('band-x').value) : null });
    $('band-on').addEventListener('change', band);
    $('band-x').addEventListener('change', () => { if ($('band-on').checked) band(); });
  },
  /* the menu: cameras found (camera_probe at start and on request) + the selected one + "search again" */
  fill(cam, free) {
    const sel = $('cam-select'), cur = String(cam.selected);
    const opts = [];
    for (const c of cam.cameras || []) {
      const v = String(c.index);
      opts.push([v, camLabel(v) + (c.busy ? '（被其他程序占用）' : c.wh ? ` · ${c.wh[0]}×${c.wh[1]}` : '')]);
    }
    if (!opts.some(([v]) => v === cur)) opts.unshift([cur, camLabel(cur)]);
    opts.push(['__probe', cam.probing ? '正在查找摄像头…' : '↻ 重新查找摄像头']);
    const key = JSON.stringify([opts, cur]);
    sel.disabled = !free || Camera.switching || cam.probing;
    if (key === Camera.key || document.activeElement === sel) return;   // do not rebuild a menu the user has open
    Camera.key = key;
    sel.innerHTML = '';
    for (const [v, t] of opts) sel.add(new Option(t, v));
    sel.value = cur;
  },
  show(st, free) {
    const cam = st.camera;
    Camera.fill(cam, free);
    const opening = cam.opening !== null && cam.opening !== undefined;
    $('kv-cam').textContent = cam.running ? `${cam.wh ? cam.wh.join('×') : ''} · ${cam.backend || ''} · ${cam.detectors} 检测线程`
      : opening ? '正在打开…' : '关';
    $('kv-fps').textContent = cam.running ? `${fmt(cam.fps, 1)} fps` + (cam.dropped ? ` · 丢 ${cam.dropped}` : '') : '—';
    const msg = cam.running ? '' : opening ? `正在打开${camLabel(cam.opening)}…` : cam.error || cam.note || '正在打开摄像头…';
    $('cam-err').hidden = !(cam.error && !cam.running && !opening);
    $('cam-err').textContent = cam.error || '';
    const empty = $('ov-empty');
    empty.hidden = cam.running;
    empty.textContent = msg;
    empty.classList.toggle('err', !!(cam.error && !opening));
    $('video').style.visibility = cam.running || Colours.frozen ? 'visible' : 'hidden';
    $('cam-slow').hidden = !(cam.running && cam.fps > 0 && cam.fps < 25);
    const b = st.params.band_x_min, on = b !== null && b !== undefined;
    $('band-on').checked = on;
    $('band-on').disabled = $('band-x').disabled = !free;
    if (on && document.activeElement !== $('band-x')) $('band-x').value = Number(b).toFixed(2);
  },
};

/* the preview, one frame per request (see glove_console/web.py: an endless MJPEG <img> stream can be held back by
   the browser and does not come back after a restart) */
const Video = {
  seq: -1,
  url: null,
  async loop() {
    const img = $('video');
    while (Page.alive) {
      try {
        const r = await fetch(`/frame.jpg?after=${Video.seq}`, { cache: 'no-store' });
        if (r.status === 200) {
          Video.seq = Number(r.headers.get('X-Seq'));
          const url = URL.createObjectURL(await r.blob()), old = Video.url;
          Video.url = url;
          img.src = url;
          if (old) setTimeout(() => URL.revokeObjectURL(old), 500);
        } else if (r.status !== 204) await sleep(1000);
      } catch (e) {
        await sleep(1000);                                           // the page's program is not reachable
      }
    }
  },
};

/* ------------------------------------------------------------------ colour card (collect, control) */

/* colour range sliders: [id, margin key, label, slider min, slider max, number min, number max] */
const C_TUNE = [
  ['c_dh', 'dh', '色相 ±（在取到的色相范围两边放宽）', 0, 45, 0, 90],
  ['c_ds', 'ds', 'S 余量（0 = 取色时自动定的饱和度下限；往右放宽，往左收紧、排除皮肤）', -100, 100, -255, 255],
  ['c_dv', 'dv', 'V 余量（0 = 取色时定的亮度下限；往右放宽，暗处也匹配；往左收紧）', -100, 100, -255, 255],
  ['c_min_area', 'min_area', '最小色块（px，比它小的块不算）', 1, 600, 1, 100000],
];

const Colours = {
  editing: {},                                                       // key -> time of the last change on this page
  timers: {},
  /* at most one colour_set per key every 120 ms while a slider is dragged; the last value is always sent */
  send(key, v) {
    const t = Colours.timers[key] || (Colours.timers[key] = { timer: null, at: 0, v: null });
    t.v = v;
    Colours.editing[key] = Date.now();
    const go = () => { t.timer = null; t.at = Date.now(); api('colour_set', { [key]: t.v }); };
    const wait = 120 - (Date.now() - t.at);
    if (wait <= 0) go();
    else if (!t.timer) t.timer = setTimeout(go, wait);
  },
  bind() {
    $('colour-tune').innerHTML = '<label class="check"><input type="checkbox" id="c_view"> 掩膜视图：只亮出被当成色块的像素</label>'
      + C_TUNE.map(([id, , label, lo, hi, nlo, nhi]) => `<label class="field"><span>${label}</span><div class="slider">`
        + `<input type="range" id="${id}_r" min="${lo}" max="${hi}" step="1"><input type="number" id="${id}" min="${nlo}" max="${nhi}" step="1"></div></label>`).join('')
      + '<p class="hint">拖动立即生效：画面、上面每个颜色的 H / S / V 范围和检出率一起更新。</p>';
    for (const [id, key] of C_TUNE) {
      const r = $(id + '_r'), n = $(id);
      r.addEventListener('input', () => { n.value = r.value; Colours.send(key, Number(r.value)); });
      n.addEventListener('change', () => { r.value = n.value; Colours.send(key, Number(n.value)); });
    }
    $('c_view').addEventListener('change', () => api('colour_set', { view: $('c_view').checked }));
    $('btn-freeze').onclick = () => api(Colours.frozen ? 'colour_done' : 'colour_freeze');
    $('btn-cundo').onclick = () => api('colour_undo');
    $('btn-cclear').onclick = () => { if (confirm('清空所有颜色？')) api('colour_clear'); };
    $('btn-cload').onclick = () => api('colour_load');
    Colours.bindPicking();
  },
  frozen: false,
  show(st, free) {
    const wr = st.wrist;
    if (!wr) return;
    Colours.frozen = wr.frozen;
    for (const [id, key] of C_TUNE) {
      const r = $(id + '_r'), n = $(id), v = key === 'min_area' ? wr.min_area : wr.margins[key];
      const mine = Date.now() - (Colours.editing[key] || 0) < 1000 || document.activeElement === n;
      if (!mine) {                                                   // not while this page is changing it
        if (String(n.value) !== String(v)) n.value = v;
        if (String(r.value) !== String(v)) r.value = v;
      }
      r.disabled = n.disabled = !free;
    }
    $('c_view').checked = wr.view;
    const per = wr.per_colour || [];
    $('colours').innerHTML = wr.colours.length ? wr.colours.map((c, i) => {
      let note = '';
      if (wr.frozen && c.elsewhere !== null) note = `其他处 ${c.elsewhere.toFixed(2)}%`;
      else if (!wr.frozen && per[i] !== undefined) note = `${Math.round(per[i] * 100)}%`;
      return `<div class="c ${c.warn.length ? 'warn' : ''}"><i style="background:${c.rgb}"></i><span>#${i} ${c.label}</span><b>${note}</b>`
        + (c.warn.length ? `<small>${c.warn.join('；')}</small>` : '') + '</div>';
    }).join('') : '<span class="hint">还没有颜色：冻结画面取色，或载入上次的颜色</span>';
    $('btn-freeze').textContent = wr.frozen ? '完成取色' : '冻结画面取色';
    $('btn-freeze').classList.toggle('primary', wr.frozen);
    $('btn-freeze').disabled = !free || (!wr.frozen && !st.camera.running);
    for (const id of ['btn-cundo', 'btn-cclear']) $(id).disabled = !free || !wr.colours.length;
    $('btn-cload').disabled = !free;
    document.querySelector('.video').classList.toggle('picking', wr.frozen);
    $('ov-pick').hidden = !wr.frozen;
    $('kv-patch').textContent = wr.frozen ? '取色中（跟踪暂停）'
      : !wr.colours.length ? '未设颜色'
      : wr.rate !== undefined && st.camera.running ? `${Math.round(wr.rate * 100)}% · ${fmt(wr.n_vis, 1)} 色 / 帧 · ${fmt(wr.ms, 1)} ms` : '—';
  },
  bindPicking() {
    const box = document.querySelector('.video'), sel = $('pick-box'), img = $('video');
    img.draggable = false;
    let start = null;
    const at = (ev) => {                                               // image-normalised, object-fit: contain
      const r = img.getBoundingClientRect(), iw = img.naturalWidth || 16, ih = img.naturalHeight || 9;
      const k = Math.min(r.width / iw, r.height / ih), w = iw * k, h = ih * k;
      const left = r.left + (r.width - w) / 2, top = r.top + (r.height - h) / 2;
      const cl = (v) => Math.min(1, Math.max(0, v));
      return { x: cl((ev.clientX - left) / w), y: cl((ev.clientY - top) / h), left, top, w, h };
    };
    const show = (a, b) => {
      const cr = box.getBoundingClientRect();
      sel.hidden = false;
      sel.style.left = `${a.left - cr.left + Math.min(a.x, b.x) * a.w}px`;
      sel.style.top = `${a.top - cr.top + Math.min(a.y, b.y) * a.h}px`;
      sel.style.width = `${Math.abs(b.x - a.x) * a.w}px`;
      sel.style.height = `${Math.abs(b.y - a.y) * a.h}px`;
    };
    box.addEventListener('pointerdown', (ev) => {
      if (!Colours.frozen || ev.button !== 0) return;
      ev.preventDefault();
      start = at(ev);
      box.setPointerCapture(ev.pointerId);
      show(start, start);
    });
    box.addEventListener('pointermove', (ev) => { if (start) show(start, at(ev)); });
    const end = (ev, send) => {
      if (!start) return;
      const a = start, b = at(ev);
      start = null;
      sel.hidden = true;
      if (send) api('colour_pick', { box: [a.x, a.y, b.x, b.y] });
    };
    box.addEventListener('pointerup', (ev) => end(ev, true));
    box.addEventListener('pointercancel', (ev) => end(ev, false));
  },
};

function videoOverlay(st, aName) {
  const cam = st.camera, cs = st.params.a_hand === 'L' ? 1 : 0;
  const counting = st.trial && st.trial.countdown !== null && st.trial.countdown > 0;
  $('ov-det').innerHTML = !cam.running ? ''
    : cam.detecting && !counting
      ? `<span class="tag c ${cam.det[cs] > 0.5 ? '' : 'off'}">c ${cs === 0 ? '左' : '右'} ${pct(cam.det[cs])}</span>`
        + `<span class="tag a ${cam.det[1 - cs] > 0.5 ? '' : 'off'}">a ${aName} ${pct(cam.det[1 - cs])}</span>`
      : '<span class="tag off">手部检测：倒计时结束后开始</span>';
  const tr = st.trial;
  $('ov-count').hidden = !(tr && tr.countdown !== null && tr.countdown > 0);
  if (tr && tr.countdown) $('ov-count').textContent = Math.ceil(tr.countdown);
}

function bindVideo() {
  Video.loop();
}

/* ------------------------------------------------------------------ static x–y plot */

function plotXY(canvas, series, opts = {}) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight || Number(canvas.getAttribute('height')) || 160;
  if (!w) return;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const L = 44, R = 10, T = 8, B = opts.xlabel ? 32 : 20, pw = w - L - R, ph = h - T - B;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const s of series) for (let k = 0; k < s.x.length; k++) {
    const v = s.y[k];
    if (v === null || v === undefined) continue;
    x0 = Math.min(x0, s.x[k]); x1 = Math.max(x1, s.x[k]); y0 = Math.min(y0, v); y1 = Math.max(y1, v);
  }
  for (const r of opts.refs || []) if (r.v !== null && r.v !== undefined) { y0 = Math.min(y0, r.v); y1 = Math.max(y1, r.v); }
  if (opts.y0 !== undefined) y0 = Math.min(y0, opts.y0);
  if (opts.xrange) [x0, x1] = opts.xrange;
  g.font = '11px ui-monospace, Consolas, monospace';
  if (!Number.isFinite(x0) || !Number.isFinite(y0)) {
    g.fillStyle = css('--ink-3'); g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(opts.empty || '没有数据', w / 2, h / 2);
    return;
  }
  if (x1 === x0) x1 = x0 + 1;
  const pad = (y1 - y0) * 0.08 || 0.1; y0 -= opts.y0 !== undefined ? 0 : pad; y1 += pad;
  const X = (x) => L + ((x - x0) / (x1 - x0)) * pw, Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * ph;
  g.strokeStyle = css('--line'); g.fillStyle = css('--ink-3'); g.lineWidth = 1;
  g.textAlign = 'right'; g.textBaseline = 'middle';
  for (let k = 0; k <= 4; k++) {
    const v = y0 + (y1 - y0) * k / 4, y = Y(v);
    g.beginPath(); g.moveTo(L, y); g.lineTo(L + pw, y); g.stroke();
    g.fillText(v.toFixed(opts.dec ?? 2), L - 6, y);
  }
  g.textAlign = 'center'; g.textBaseline = 'top';
  for (let k = 0; k <= 4; k++) {
    const v = x0 + (x1 - x0) * k / 4;
    g.fillText(v.toFixed(opts.xdec ?? 1), X(v), T + ph + 5);
  }
  if (opts.xlabel) g.fillText(opts.xlabel, L + pw / 2, T + ph + 18);
  for (const r of opts.refs || []) {
    if (r.v === null || r.v === undefined) continue;
    g.strokeStyle = css(r.color || '--ref'); g.setLineDash([5, 4]); g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(L, Y(r.v)); g.lineTo(L + pw, Y(r.v)); g.stroke();
    g.setLineDash([]);
  }
  for (const s of series) {
    g.strokeStyle = s.raw || css(s.color || '--s1'); g.lineWidth = s.width || 1.8; g.lineJoin = 'round';
    g.globalAlpha = s.alpha ?? 1;
    g.setLineDash(s.dash ? [4, 3] : []);
    g.beginPath();
    let pen = false;
    for (let k = 0; k < s.x.length; k++) {
      const v = s.y[k];
      if (v === null || v === undefined || (s.gap && k > 0 && s.x[k] - s.x[k - 1] > s.gap)) { pen = false; if (v === null || v === undefined) continue; }
      const x = X(s.x[k]), y = Y(v);
      if (pen) g.lineTo(x, y); else g.moveTo(x, y);
      pen = true;
    }
    g.stroke();
    g.setLineDash([]);
    g.globalAlpha = 1;
  }
}

/* a few distinguishable colours for overlaid trial curves (light / dark themes both readable) */
const TRACE = ['#2463eb', '#e07a1f', '#1f9d55', '#c2410c', '#7c3aed', '#0e7490', '#b91c1c', '#4d7c0f', '#a21caf', '#64748b'];

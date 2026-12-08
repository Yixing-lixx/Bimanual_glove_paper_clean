'use strict';
/* ① Collection page: one session's bare-hand trials (glove_console/collect.py). */

let S = null, inited = false, rows = [], lastName = null, curveName = null, sessKey = null;

const usable = (r) => r.use && r.has_landmarks && !r.short && (!r.patch_worn || (r.patch ?? 0) >= 0.3);
const mine = (r) => S && r.task === S.params.task && r.a_hand === S.params.a_hand;

async function refreshSessions() {
  const list = await getJSON('sessions') || [];
  const sel = $('sess-select'), cur = (S && S.session) || sel.value;
  sel.innerHTML = '';
  if (!list.length) sel.add(new Option('— 还没有会话 —', ''));
  for (const s of list) sel.add(new Option(`${s.name} · ${s.n_collect} 个采集`, s.name));
  if (cur && list.some((s) => s.name === cur)) sel.value = cur;
}

async function refreshTrials() {
  rows = (await getJSON('trials')) || [];
  renderTrials();
}

async function openSession(name, subject) {
  if (!name && !subject && !confirm('受试者 ID 为空，会话会叫 日期_anon。继续？')) return;
  const j = await api('session_open', { name, subject });
  if (!j.ok) return;
  await refreshSessions();
  await refreshTrials();
}

function renderTrials() {
  if (!S) return;
  const list = rows.filter(mine), use = list.filter(usable);
  const withPatch = use.filter((r) => r.patch_worn);
  const ys = use.filter((r) => r.y_p5 !== null && r.y_p95 !== null);
  const lo = (v, th) => (v !== null && v !== undefined && v < th) ? ' bad' : '';
  let h = '<tr><th>用于训练</th><th>#</th><th>方式</th><th>时长 s</th><th>c 检出</th><th>a 检出</th><th>色块</th><th>y 5–95%</th><th>问题</th></tr>';
  for (const r of list.slice().reverse()) {
    const probs = [...r.problems];
    if (r.short) probs.push('不到中位时长一半（训练时去掉）');
    h += `<tr class="${r.use ? '' : 'off'} ${r.name === curveName ? 'sel' : ''}" data-name="${esc(r.name)}">`
      + `<td class="use"><input type="checkbox" data-name="${esc(r.name)}" ${r.use ? 'checked' : ''}></td>`
      + `<td>${r.n}</td><td>${r.patch_worn ? '色块' : '裸手'}</td><td>${fmt(r.duration, 1)}</td>`
      + `<td class="${lo(r.det_c, 0.8)}">${pct(r.det_c)}</td><td class="${lo(r.det_a, 0.8)}">${pct(r.det_a)}</td>`
      + `<td class="${r.patch_worn ? lo(r.patch, 0.3) : ''}">${r.patch_worn ? pct(r.patch) : '—'}</td>`
      + `<td>${r.y_p5 !== null && r.y_p5 !== undefined ? `${fmt(r.y_p5, 2)}–${fmt(r.y_p95, 2)}` : '—'}</td>`
      + `<td class="prob">${esc(probs.join('；'))}${(r.warnings || []).length ? `<span class="warnnote">${probs.length ? '；' : ''}${esc(r.warnings.join('；'))}</span>` : ''}</td></tr>`;
  }
  if (!list.length) h += `<tr class="empty"><td colspan="9">${S.session ? `本会话还没有 ${esc(S.params.task)}（a = ${handName(S.params.a_hand)}）的采集 trial` : '先开始或继续一个会话'}</td></tr>`;
  $('trials').innerHTML = h;
  for (const cb of $('trials').querySelectorAll('input[type=checkbox]')) {
    cb.onclick = (ev) => ev.stopPropagation();
    cb.onchange = () => api('trial_use', { name: cb.dataset.name, use: cb.checked }).then(refreshTrials);
  }
  for (const tr of $('trials').querySelectorAll('tr[data-name]')) tr.onclick = () => showCurve(tr.dataset.name);
  const secs = use.reduce((a, r) => a + (r.duration || 0), 0);
  $('collect-sum').textContent = `可用 ${use.length} 个（${secs.toFixed(0)} s）· 其中带色块 ${withPatch.length} 个`;
  const nx = $('next'), need = S.min_trials || 5;
  if (!S.session) { nx.className = 'big-msg warn'; nx.textContent = '先开始或继续一个会话'; }
  else if (use.length < need) { nx.className = 'big-msg warn'; nx.textContent = `可用 ${use.length} 个：至少还要 ${need - use.length} 个（建议共 10–15 个）`; }
  else {
    nx.className = 'big-msg ok';
    nx.textContent = `可用 ${use.length} 个，可以训练${use.length < 10 ? '（建议再录几个到 10–15 个）' : ''}。训练页：python -m glove_console.train`;
  }
  Plot.ref = ys.length ? [Math.min(...ys.map((r) => r.y_p5)), Math.max(...ys.map((r) => r.y_p95))] : null;
}

const Plot = { data: null, ref: null };

async function showCurve(name) {
  if (!name) return;
  curveName = name;
  const d = await getJSON('curve', { name });
  if (!d) return;
  Plot.data = d;
  const r = rows.find((x) => x.name === name);
  $('curve-title').textContent = `a 手 y · ${name}` + (r ? ` · ${fmt(r.duration, 1)} s · a 检出 ${pct(r.det_a)}` : '');
  renderTrials();
  drawCurve();
}

function drawCurve() {
  const d = Plot.data;
  plotXY($('ch-curve'), d ? [{ x: d.t, y: d.y, color: '--s1' }] : [],
    { xlabel: '时间（s）', dec: 2, refs: Plot.ref ? [{ v: Plot.ref[0] }, { v: Plot.ref[1] }] : [], empty: '录完一个 trial 后显示它的 y 曲线' });
}

function checks(st) {
  const p = st.params, cam = st.camera, wr = st.wrist, cs = p.a_hand === 'L' ? 1 : 0, det = cam.det || [0, 0];
  let h = st.session ? li('ok', `会话 ${esc(st.session)}`) : li('bad', '先开始或继续一个会话（左栏）');
  if (cam.running) {
    h += li(cam.fps >= 25 ? 'ok' : 'bad', cam.fps >= 25 ? `摄像头 ${fmt(cam.fps, 0)} fps` : `摄像头只有 ${fmt(cam.fps, 0)} fps（需要约 30：时间特征按 30 fps 算）`);
    h += cam.detecting && st.mode === 'trial'
      ? li(det[cs] > 0.8 && det[1 - cs] > 0.8 ? 'ok' : 'warn', `双手检出（近 2 s）：c ${pct(det[cs])} · a ${pct(det[1 - cs])}`)
      : li('ok', '手部检测（MediaPipe）在倒计时结束后开始：开始时两只手都放在画面里');
  } else h += li(cam.error ? 'bad' : 'warn', cam.error ? `摄像头：${esc(cam.error)}` : '摄像头正在打开…');
  if (p.collect_mode === 'patch') {
    if (!wr.colours.length) h += li('bad', '选了"带色块"：先取色（左栏），或改选"裸手"');
    else if (wr.frozen) h += li('warn', '取色中：按"完成取色"');
    else h += li(cam.running && wr.rate !== undefined && wr.rate > 0.7 ? 'ok' : 'warn', `色块 ${wr.colours.length} 色 · 检出 ${cam.running && wr.rate !== undefined ? pct(wr.rate) : '—'}（要 > 70%）`);
  } else h += li('warn', '裸手采集：模型的 a 手腕只能用 MediaPipe 训练，戴手套控制时色块直接当腕点（有固定偏差）');
  $('checks').innerHTML = h;
}

function update(st) {
  const first = !inited;
  S = st;
  const p = st.params, cam = st.camera, free = st.mode === 'idle';
  if (first) {
    inited = true;
    $('subject').value = p.subject || '';
    refreshSessions();
  }
  setSeg('task', p.task); setSeg('a_hand', p.a_hand); setSeg('collect_mode', p.collect_mode);
  for (const id of ['task', 'a_hand', 'collect_mode']) for (const b of $(id).querySelectorAll('button')) b.disabled = !free;
  for (const id of ['btn-new', 'btn-continue', 'subject', 'sess-select']) $(id).disabled = !free;
  $('c-hand-note').textContent = `c 手（输入手）= ${p.a_hand === 'L' ? '右手' : '左手'}`;
  $('mode-note').innerHTML = p.collect_mode === 'patch'
    ? '<b>带色块</b>（推荐）：a 手腕戴着色块采集，模型直接用色块位置训练，和戴手套控制时的输入一样。'
    : '<b>裸手</b>：不戴色块。模型用 MediaPipe 的 a 手腕训练；戴手套控制时色块位置直接当腕点用（不标定偏移），色块和腕点之间的距离会变成固定偏差。';
  $('colour-card').hidden = p.collect_mode !== 'patch';

  // session
  $('kv-session').textContent = st.session || '未打开';
  $('kv-folder').textContent = st.session ? `glove_sessions/${st.session}` : '—';
  chip('chip-session', st.session ? 'ok' : '', st.session ? `会话 ${st.session}` : '会话：未打开');
  const sk = `${st.session}|${p.task}|${p.a_hand}`;
  if (sk !== sessKey) { sessKey = sk; refreshTrials(); }

  // header
  const mode = $('mode');
  mode.textContent = MODE[st.mode] || st.mode;
  mode.className = 'mode ' + st.mode;
  const camWarn = cam.running && (cam.fps < 27 || cam.backlog > 5 || cam.dropped > 0);
  chip('chip-camera', !cam.running ? (cam.error ? 'bad' : '') : camWarn ? 'warn' : 'ok', cam.running ? `摄像头：${fmt(cam.fps, 0)} fps` : cam.error ? '摄像头：打不开' : '摄像头：打开中');
  const ban = $('banner');
  if (!cam.running && cam.error) { ban.className = 'banner'; ban.hidden = false; ban.textContent = cam.error; }
  else ban.hidden = true;

  Camera.show(st, free);
  Colours.show(st, free);
  videoOverlay(st, p.a_hand === 'L' ? '左' : '右');
  checks(st);

  // trial
  const tr = st.trial;
  $('btn-start').disabled = !free;
  $('btn-stop').disabled = !['trial', 'countdown'].includes(st.mode);
  $('ov-mode').innerHTML = st.mode === 'idle' ? '' : `<span class="tag">${MODE[st.mode]}${tr ? ` · #${tr.n}` : ''}</span>`;
  $('trialbar').textContent = tr ? `trial #${tr.n} · ${fmt(tr.elapsed, 1, ' s')} · ${tr.frames} 帧 · → ${st.session}/${tr.folder}`
    : st.session ? `会话 ${st.session} · ${p.task} · a = ${handName(p.a_hand)} · ${p.collect_mode === 'patch' ? '带色块' : '裸手'}` : '—';

  const ls = st.last_summary;
  if (ls && ls.name !== lastName) {
    lastName = ls.name;
    refreshTrials().then(() => showCurve(ls.name));
    if (ls.problems && ls.problems.length) toast(`${ls.name}：不用于训练（${ls.problems.join('；')}）`);
  }
  renderLogs(st.logs);
}

function start() {
  if (!S) return;
  if (!S.session) { toast('先开始或继续一个会话（左栏）'); return; }
  api('start', { notes: $('notes').value }).then((j) => { if (j.ok) $('notes').value = ''; });
}

navBar('collect');
Camera.bind();
Colours.bind();
bindVideo();
bindSeg('task', (v) => api('params', { task: v }));
bindSeg('a_hand', (v) => api('params', { a_hand: v }));
bindSeg('collect_mode', (v) => api('params', { collect_mode: v }));
$('btn-new').onclick = () => openSession(null, $('subject').value.trim());
$('btn-continue').onclick = () => { if ($('sess-select').value) openSession($('sess-select').value); };
$('btn-start').onclick = start;
$('btn-stop').onclick = () => api('stop');
$('btn-void').onclick = () => { if (confirm('上一个采集 trial 不用于训练（文件保留）？')) api('void_last').then(refreshTrials); };
document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape') { if (S && ['countdown', 'trial'].includes(S.mode)) { ev.preventDefault(); api('stop'); } return; }
  if (ev.code !== 'Space' || ev.repeat) return;
  const t = ev.target;
  if (t && (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable)) return;
  ev.preventDefault();
  if (!S) return;
  if (['countdown', 'trial'].includes(S.mode)) api('stop');
  else if (S.mode === 'idle') start();
});
document.addEventListener('keyup', (ev) => { if (ev.code === 'Space' && ev.target && ev.target.tagName === 'BUTTON') ev.preventDefault(); });
window.addEventListener('resize', drawCurve);
connectEvents(update, () => { chip('chip-session', 'bad', '页面后台已断开'); $('mode').textContent = '离线'; });
startHeartbeat();
drawCurve();

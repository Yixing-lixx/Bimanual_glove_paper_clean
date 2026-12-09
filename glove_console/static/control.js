'use strict';
/* ③ Control page (glove_console/control.py): a model drives outlet 28 while the a hand wears the glove. */

const WINDOW_S = 15;
const PARAM_INPUTS = ['notes', 'p_max', 'p_min', 'y_lo', 'y_hi', 'rate', 'smooth_tau', 'lost_ms', 'lost_action',
  'max_s', 'countdown', 'margin', 'confirm', 'record', 'record_video', 'dry_run', 'lock_c_hand',
  'test_lo', 'test_hi', 'test_period', 'test_cycles', 'test_periods', 'test_adc_hz'];
const TEST_INPUTS = ['test_lo', 'test_hi', 'test_period', 'test_cycles', 'test_periods', 'test_adc_hz'];
const TEST_LABEL = { sine: '正弦', triangle: '三角波', square: '方波', step: '阶跃', manual: '手动' };
const PAUSE_S = 2;                                                     // = config.TEST_PAUSE_S
const GROUPS = [['Direct', ['Direct-Linear', 'Direct-GMR', 'Direct-GB', 'Direct-LSTM']],
  ['Staged-T（等时分段，门控 z_rel）', ['Staged-T-Linear', 'Staged-T-GMR']],
  ['Staged-rel（两手关系分段，门控 z_rel）', ['Staged-rel-Linear', 'Staged-rel-GMR']]];

let S = null, inited = false, models = [], sessions = [], modelsKey = null, methodKey = null, lastName = null;
let autoSession = false, results = {}, resultsSession = null, listedSession = null;
const buf = { t: [], y: [], pc: [], pm: [] };

/* ------------------------------------------------------------------ params */

function readInput(el) {
  if (el.type === 'checkbox') return el.checked;
  if (el.type === 'number' || el.type === 'range') return el.value === '' ? null : Number(el.value);
  return el.value;
}

function bindInputs() {
  for (const key of PARAM_INPUTS) $(key).addEventListener('change', () => api('params', { [key]: readInput($(key)) }));
  bindSeg('invert', (v) => api('params', { invert: v === 'true' }));
  bindSeg('test_kind', (v) => { api('params', { test_kind: v }); showTestPlan(); });
  bindSeg('a_wrist', (v) => api('params', { a_wrist: v }));
  const link = (rangeId, numId, live) => {
    $(rangeId).addEventListener('input', () => { $(numId).value = $(rangeId).value; live && live(); });
    $(rangeId).addEventListener('change', () => api('params', { [numId]: Number($(rangeId).value) }));
    $(numId).addEventListener('input', () => { $(rangeId).value = $(numId).value; });
  };
  let hiTimer = null;
  link('p_max_r', 'p_max', showTestPlan);
  link('test_hi_r', 'test_hi', () => {                                // the manual test follows the slider
    clearTimeout(hiTimer);
    hiTimer = setTimeout(() => api('params', { test_hi: Number($('test_hi').value) }), 60);
    showTestPlan();
  });
  for (const k of [...TEST_INPUTS, 'p_max', 'rate']) $(k).addEventListener('input', showTestPlan);
  $('model').addEventListener('change', () => { if ($('model').value) loadModel(JSON.parse($('model').value)); });
  $('eval_on').addEventListener('change', () => api('eval', { on: $('eval_on').checked }));
  bindSeg('eval_task', (v) => api('eval', { task: v }));
  $('btn-eval-next').addEventListener('click', () => api('eval_next'));
  for (const b of $('eval-marks').querySelectorAll('button')) b.addEventListener('click', () => api('eval_mark', { mark: b.dataset.v }));
  $('method').addEventListener('change', () => api('params', { method: $('method').value }));
}

function initForm(p) {
  for (const key of PARAM_INPUTS) {
    const el = $(key);
    if (p[key] === undefined) continue;
    if (el.type === 'checkbox') el.checked = !!p[key];
    else el.value = p[key] === null ? '' : p[key];
  }
  $('p_max_r').value = p.p_max;
  $('test_hi_r').value = p.test_hi;
  setSeg('invert', String(p.invert)); setSeg('test_kind', p.test_kind);
  $('p_max_r').max = $('p_max').max = S.hard_max;
  $('kv-hard').textContent = `${S.hard_max} kPa（代码硬上限）`;
  showTestPlan();
}

/* ------------------------------------------------------------------ glove test (O13, CO13-1) */

function testForm() {
  const on = $('test_kind').querySelector('button.on'), num = (k) => Number($(k).value);
  const kind = on ? on.dataset.v : ((S && S.params.test_kind) || 'sine');
  const list = $('test_periods').value.split(/[,，;；\s]+/).filter((x) => x !== '').map(Number);
  return { kind, lo: num('test_lo'), hi: num('test_hi'), cycles: Math.round(num('test_cycles')), adc: num('test_adc_hz'),
    periods: list.length ? list : [num('test_period')], listBad: list.some((x) => !Number.isFinite(x)) };
}

function showTestPlan() {                                              // the test's plan and the rate-limit warning
  if (!S) return;
  const f = testForm(), pmax = Math.min(Number($('p_max').value), S.hard_max), rate = Number($('rate').value) || S.params.rate;
  const manual = f.kind === 'manual';
  $('test-lo-field').hidden = manual;
  $('test-period-fields').hidden = $('test-periods-field').hidden = manual;
  $('test_hi_r').max = pmax;
  const bad = [], warn = [];
  if (f.hi > pmax) bad.push(`最高气压 ${f.hi} kPa 超过 p_max ${pmax} kPa：先在「气压映射」里调 p_max（硬上限 ${S.hard_max} kPa）`);
  if (!manual) {
    if (!(f.lo >= 0 && f.lo < f.hi)) bad.push('最低气压要 ≥ 0 且低于最高气压');
    if (f.listBad) bad.push('一串周期的格式不对（例：4, 2, 1, 0.5）');
    else if (f.periods.some((x) => !(x >= 0.2))) bad.push('周期至少 0.2 s');
    if (!(f.cycles >= 1)) bad.push('周期数至少 1');
  }
  const amp = f.hi - f.lo, slope = (per) => f.kind === 'sine' ? Math.PI * amp / per : f.kind === 'triangle' ? 2 * amp / per : null;
  let plan;
  if (manual) plan = `手动：保持在最高气压 ${f.hi} kPa，拖动即时生效，按「停止」结束`;
  else {
    const total = f.periods.reduce((s, x) => s + f.cycles * x, 0) + PAUSE_S * (f.periods.length - 1);
    plan = `${TEST_LABEL[f.kind]} ${f.lo}–${f.hi} kPa · 周期 ${f.periods.join('、')} s × ${f.cycles}`
      + (f.periods.length > 1 ? ` · 各段之间泄压停 ${PAUSE_S} s` : '') + ` · 共约 ${fmt(total, 1, ' s')}`;
    const over = f.periods.filter((x) => slope(x) !== null && slope(x) > rate);
    if (over.length && amp > 0) {
      const need = f.kind === 'sine' ? Math.PI * amp / rate : 2 * amp / rate;
      warn.push(`周期 ${over.join('、')} s 的最大斜率 ${over.map((x) => slope(x).toFixed(0)).join('、')} kPa/s 超过速率限制 ${rate} kPa/s：`
        + `这些段测到的是限速后的指令。不限速要周期 ≥ ${need.toFixed(2)} s，或把幅度（最高 − 最低）减到 ≤ ${(rate * Math.min(...over) / (f.kind === 'sine' ? Math.PI : 2)).toFixed(0)} kPa。`);
    }
    if (['square', 'step'].includes(f.kind) && amp > 0) plan += ` · 边沿按速率限制爬升 ${fmt(amp / rate, 2, ' s')}`;
  }
  plan += ` · ADC ${f.adc} Hz（平时 20）`;
  $('test-plan').textContent = plan;
  const w = $('test-warn');
  w.hidden = !bad.length && !warn.length;
  w.className = 'big-msg ' + (bad.length ? 'bad' : 'warn');
  w.textContent = [...bad, ...warn].join('；');
}

function showTest(st, idle) {
  const t = st.test, ls = st.last_summary;
  for (const b of $('test_kind').querySelectorAll('button')) b.disabled = !idle;
  for (const k of TEST_INPUTS) if (k !== 'test_hi') $(k).disabled = !idle;
  if (t) {
    $('test-live').textContent = `${t.label} · ${fmt(t.elapsed, 1)}${t.duration ? ` / ${fmt(t.duration, 1)}` : ''} s`
      + (t.seg !== null && t.n_seg > 1 ? ` · 第 ${t.seg + 1} / ${t.n_seg} 段（周期 ${t.period} s）${t.vent ? ' 泄压中' : ''}` : '')
      + ` · ADC ${t.adc_hz ? fmt(t.adc_hz, 1) : '—'} Hz（设定 ${fmt(t.adc_set, 0)}）· 记录 → ${st.session}/${t.folder}`;
  } else if (ls && /_glovetest_/.test(ls.name)) {
    $('test-live').textContent = `上一次 ${ls.name}：${ls.reason} · ${fmt(ls.duration_s, 1, ' s')} · ADC ${ls.adc_n ?? '—'} 个回复，达到 ${fmt(ls.adc_hz_reached, 1)} Hz`;
  } else $('test-live').textContent = '';
}

/* ------------------------------------------------------------------ session / model / station */

async function refreshSessions() {
  sessions = (await getJSON('sessions')) || [];
  const sel = $('sess-select'), cur = (S && S.session) || sel.value;
  sel.innerHTML = '';
  if (!sessions.length) sel.add(new Option('— 还没有会话（点「新建 / 打开今天的会话」） —', ''));
  for (const s of sessions) sel.add(new Option(`${s.name} · ${s.n_collect} 采集 · ${s.n_control} 控制 · ${s.models.length} 模型`, s.name));
  if (cur && sessions.some((s) => s.name === cur)) sel.value = cur;
}

async function openSession(name) {
  if (!name) return;
  const j = await api('session_open', { name });
  if (j.ok) await afterOpen(name);
}

async function openToday() {                                          // <date>_<subject>, created when missing (O12)
  const j = await api('session_today', { subject: $('sess-subject').value.trim() || 'p2' });
  if (!j.ok) return;
  await refreshSessions();
  await afterOpen(j.result.name);
}

async function afterOpen(name) {
  await refreshModels();
  const s = sessions.find((x) => x.name === name);
  const own = s ? s.models.slice().sort((a, b) => String(b.fitted).localeCompare(String(a.fitted))) : [];
  if (own.length && (!S.model || S.model.source !== name)) loadModel({ kind: 'session', source: name, task: own[0].task, a_hand: own[0].a_hand });
}

async function refreshModels() {
  models = (await getJSON('models')) || [];
  const sel = $('model'), cur = S && S.model;
  sel.innerHTML = '';
  if (!cur) sel.add(new Option('— 选择模型 —', ''));
  const label = (m) => m.kind === 'paper' ? `${m.session} · ${m.task} · a = ${handName(m.a_hand)}（论文）`
    : `${m.session} · ${m.task} · a = ${handName(m.a_hand)}` + (m.best ? ` · ${m.best} R² ${fmt(m.best_r2, 2)}` : ' · 未评估') + (m.reliable === false ? ' · 不可靠' : '');
  const evalOn = S && S.eval && S.eval.on;                            // evaluation mode: p2's cL bundles only (O9)
  const groups = evalOn ? [['评估模式：p2 cL（a = 右手）', models.filter((m) => m.kind === 'paper' && m.session === 'p2' && m.a_hand === 'R')]]
    : [['本会话', models.filter((m) => m.kind === 'session' && S && m.session === S.session)],
      ['其他会话', models.filter((m) => m.kind === 'session' && (!S || m.session !== S.session))],
      ['论文 p1–p10（MediaPipe 腕点，色块偏移为 0）', models.filter((m) => m.kind === 'paper')]];
  for (const [name, list] of groups) {
    if (!list.length) continue;
    const g = document.createElement('optgroup');
    g.label = name;
    for (const m of list) g.appendChild(new Option(label(m), JSON.stringify({ kind: m.kind, source: m.session, task: m.task, a_hand: m.a_hand })));
    sel.appendChild(g);
  }
  if (cur) {
    const v = JSON.stringify({ kind: cur.kind, source: cur.source, task: cur.task, a_hand: cur.a_hand });
    if ([...sel.options].some((o) => o.value === v)) sel.value = v;
  }
}

function loadModel(m) {
  api('load_model', m).then((j) => { if (j.ok) { $('y_lo').value = ''; $('y_hi').value = ''; } });
}

function fillMethods() {
  const sel = $('method'), m = S && S.model;
  sel.innerHTML = '';
  if (!m) { sel.add(new Option('— 先选模型 —', '')); return; }
  const r2 = (k) => (m.offline_r2 && m.offline_r2[k] !== undefined) ? `  ·  R² ${m.offline_r2[k].toFixed(2)}` : '';
  for (const [label, names] of GROUPS) {
    const g = document.createElement('optgroup');
    g.label = label;
    for (const n of names) if (m.methods.includes(n)) g.appendChild(new Option(n + r2(n) + (n === m.best ? '  ·  R² 最高' : ''), n));
    if (g.children.length) sel.appendChild(g);
  }
  sel.value = S.params.method;
}

function showModel(st) {
  const m = st.model, kv = $('model-kv'), v = $('model-verdict');
  if (!m) { kv.innerHTML = '<dt>模型</dt><dd>未加载</dd>'; v.hidden = true; return; }
  const wh = st.camera.wh || m.wh;
  const offs = Object.entries(m.offsets || {}).map(([s, o]) => `${s} (${fmt(o[0] * wh[0], 0)}, ${fmt(o[1] * wh[1], 0)}) px`).join('；');
  kv.innerHTML = [
    ['模型', m.name], ['任务 · a 手', `${m.task} · ${handName(m.a_hand)}（c 手 = ${m.a_hand === 'L' ? '右手' : '左手'}）`],
    ['训练 trial', `${m.n_trials}（${(m.sessions || []).join('、')}）`], ['k（阶段数）', m.k ?? '—'],
    ['a 手腕输入', m.a_input === 'colour' ? `色块 · 偏移 ${offs}` : 'MediaPipe p0'],
    ['y 默认范围', `${m.y_range[0].toFixed(3)} – ${m.y_range[1].toFixed(3)}`],
    ['训练分辨率', `${m.wh[0]}×${m.wh[1]}`], ['拟合时间', m.fitted || '—'],
  ].map(([a, b]) => `<dt>${a}</dt><dd>${esc(b)}</dd>`).join('');
  v.hidden = false;
  if (m.best_r2 === null || m.best_r2 === undefined) { v.className = 'big-msg warn'; v.textContent = '这个模型没有留一 R²（训练时没做留一评估）'; }
  else if (m.reliable) { v.className = 'big-msg ok'; v.textContent = `留一 R² ${fmt(m.best_r2, 2)}（${m.best}）`; }
  else { v.className = 'big-msg bad'; v.textContent = `模型不可靠：留一 R² ${fmt(m.best_r2, 2)} < 0.3。加压前先试运行确认，或回训练页补采。`; }
}

async function refreshPorts() {
  const ports = (await getJSON('ports')) || [];
  const sel = $('port'), cur = sel.value;
  sel.innerHTML = '';
  for (const p of ports) sel.add(new Option(`${p.device} · ${p.description}`, p.device));
  sel.add(new Option('模拟气压站（无硬件）', 'sim'));
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
}

/* ------------------------------------------------------------------ evaluation mode (O9) */

const MARK = { success: '成功', failure: '失败', void: '不算' };

function showEval(st, free) {
  const e = st.eval, on = !!e.on, TL = e.labels || { bp: 'BP', cs: 'BO' };
  $('eval_on').checked = on;
  $('eval_on').disabled = !free;                                       // no session: today's <date>_p2 (O12)
  $('eval-body').hidden = !on;
  if (!on || !e.tally) return;
  setSeg('eval_task', e.task);
  const od = e.open, last = e.last;
  for (const b of $('eval_task').querySelectorAll('button')) b.disabled = !free || (!!od && od.task !== b.dataset.v);
  $('btn-eval-next').disabled = !free || !!od || !e.remaining[e.task];
  $('eval-seed').textContent = `会话 ${st.session}${st.session && st.session.slice(0, 8) !== st.today ? '（不是今天的）' : ''} · 种子 ${e.seed} · 已抽 ${e.n_draws} 次`;
  const cur = $('eval-cur');
  if (od && od.state === 'drawn') { cur.className = 'big-msg warn'; cur.textContent = `${TL[od.task]} 抽取 #${od.n}：${od.model} · 开始加压 trial（之前可试运行）`; }
  else if (od) { cur.className = 'big-msg warn'; cur.textContent = `${TL[od.task]} 抽取 #${od.n}：${od.model} · ${od.trial} 已结束：标记成功 / 失败 / 不算`; }
  else if (last) { cur.className = 'big-msg ok'; cur.textContent = `上一个 ${TL[last.task]} #${last.n} ${last.model}：${MARK[last.mark]}（抽下一个之前可改）`; }
  else { cur.className = 'big-msg'; cur.textContent = e.remaining[e.task] ? '按「下一个」抽取模型' : `${TL[e.task]} 所有模型已完成或终止`; }
  const target = od || last;
  for (const b of $('eval-marks').querySelectorAll('button')) {
    b.disabled = !free || !target || (b.dataset.v !== 'void' && !target.trial);
    b.classList.toggle('on', !od && !!last && last.mark === b.dataset.v);
  }
  const cell = (r, t) => {
    const c = t === e.task ? ' cur' : '';
    if (r.terminated) return `<td class="stop${c}">${r.success} / ${r.counted}</td><td class="stop${c}">终止</td>`;
    return `<td class="${c}">${r.success} / ${r.counted}</td><td class="${c}">${r.remaining}${r.pending ? '（抽中）' : ''}</td>`;
  };
  const head = ['bp', 'cs'].map((t) => `<th class="${t === e.task ? 'cur' : ''}">${TL[t]} 成功 / 计数</th><th class="${t === e.task ? 'cur' : ''}">剩余</th>`).join('');
  $('eval-tab').innerHTML = `<tr><th>模型</th>${head}</tr>` + e.tally.bp.map((r, i) => {
    const open = od && od.model === r.model ? ' class="open"' : '';
    return `<tr${open}><td>${esc(r.model)}</td>${cell(r, 'bp')}${cell(e.tally.cs[i], 'cs')}</tr>`;
  }).join('');
}

/* ------------------------------------------------------------------ colour wrist (offset) */

function showWrist(st, free) {
  const wr = st.wrist, m = st.model;
  setSeg('a_wrist', st.params.a_wrist);
  for (const b of $('a_wrist').querySelectorAll('button')) b.disabled = !free;
  $('lock_c_hand').disabled = !free || (st.params.a_wrist !== 'colour' && !st.params.lock_c_hand);
  $('lock-c-label').textContent = `锁定对侧手（自动校正为${st.params.a_hand === 'L' ? '右手' : '左手'}）`;
  const src = { model: '模型的（本会话的采集数据）', model_other: `模型的（训练会话 ${Object.keys((m && m.offsets) || {}).join('、')}）`,
    zero: '0（模型用 MediaPipe 腕点训练）' }[wr.offset_src] || wr.offset_src;
  $('kv-offset').textContent = (wr.offset_px ? `(${fmt(wr.offset_px[0], 0)}, ${fmt(wr.offset_px[1], 0)}) px` : `(${fmt(wr.offset[0], 3)}, ${fmt(wr.offset[1], 3)})`) + ` · ${src}`;
  $('kv-colours').textContent = !wr.colours.length ? '无' : wr.colours_from === 'session' ? `${wr.colours.length} 色（本会话的）` : wr.colours_from === 'picked' ? `${wr.colours.length} 色（刚取的）` : `${wr.colours.length} 色（上次的，不是本会话的）`;
  const note = $('offset-note'), zero = m && st.params.a_wrist === 'colour' && wr.offset_src === 'zero';
  note.hidden = !zero;                                               // D32: shown, never blocking
  if (zero) note.textContent = '这个模型用 MediaPipe 腕点训练，没有色块偏移：色块位置直接当腕点用，会有一个固定偏差。用带色块采集训练的模型更准。';
}

/* ------------------------------------------------------------------ checks */

function checks(st) {
  const p = st.params, m = st.model, wr = st.wrist, cam = st.camera, sta = st.station;
  let h = st.session ? li('ok', `会话 ${esc(st.session)}`) : li('bad', '先打开会话（左栏）');
  if (!m) h += li('bad', '先选模型（左栏）');
  else h += li(m.reliable === false ? 'warn' : 'ok', `模型 ${esc(m.name)} · 方法 ${esc(p.method)}`
    + (m.offline_r2 && m.offline_r2[p.method] !== undefined ? ` · 留一 R² ${m.offline_r2[p.method].toFixed(2)}` : '')
    + (m.reliable === false ? '（不可靠）' : ''));
  if (cam.running) {
    h += li(cam.fps >= 25 ? 'ok' : 'bad', cam.fps >= 25 ? `摄像头 ${fmt(cam.fps, 0)} fps` : `摄像头只有 ${fmt(cam.fps, 0)} fps（需要约 30：时间特征按 30 fps 算）`);
    if (m) {
      const r1 = m.wh[0] / m.wh[1], r2 = cam.wh ? cam.wh[0] / cam.wh[1] : r1;
      if (Math.abs(r1 - r2) > 0.01) h += li('bad', `摄像头宽高比 ${cam.wh.join('×')} 与训练 ${m.wh.join('×')} 不同`);
    }
  } else h += li('bad', cam.error ? `摄像头：${esc(cam.error)}` : '摄像头正在打开…');
  if (p.a_wrist === 'colour') {
    if (!wr.colours.length) h += li('bad', '没有色块颜色：载入本会话的，或重新取色');
    else h += li(cam.running && wr.rate !== undefined && wr.rate > 0.7 ? 'ok' : 'warn', `色块检出 ${cam.running && wr.rate !== undefined ? pct(wr.rate) : '—'}（要 > 70%）`);
    h += wr.offset_src === 'zero' ? li('warn', '偏移 0：模型用 MediaPipe 腕点训练，色块直接当腕点（有固定偏差）')
      : li('ok', `偏移：模型自带（${wr.offset_src === 'model' ? '本会话的采集数据' : '训练会话的偏移'}）`);
  } else if (p.lock_c_hand) h += li('bad', '锁定对侧手时，a 手腕来源须为腕部色块');
  else h += li('warn', 'a 手腕 = MediaPipe p0：戴手套时可能检不准');
  if (st.eval && st.eval.on) {
    const od = st.eval.open;
    h += !od ? li(p.dry_run ? 'warn' : 'bad', '评估模式：加压前先按「下一个」抽取模型')
      : od.state === 'drawn' ? li('ok', `评估模式：抽取 #${od.n} ${esc(od.model)}`)
        : li(p.dry_run ? 'warn' : 'bad', '评估模式：先标记上一个 trial');
  }
  if (p.dry_run) h += li('ok', '试运行：只预测，不加压');
  else {
    h += sta && sta.alive && !sta.standalone ? li('ok', `气压站已连接${sta.sim ? '（模拟）' : ''} · p_max ${p.p_max} kPa`)
      : li('bad', '加压需要先连接气压站（左栏），或勾选试运行');
  }
  $('checks').innerHTML = h;
}

/* ------------------------------------------------------------------ results */

async function refreshResults() {
  if (!S || !S.session) { $('rcards').innerHTML = '<span class="hint">先打开会话</span>'; return; }
  const list = ((await getJSON('trials')) || []).filter((r) => r.kind === 'control').slice(-6).reverse();
  if (!list.length) { $('rcards').innerHTML = '<span class="hint">本会话还没有控制 trial</span>'; return; }
  for (const r of list) if (!results[r.name]) results[r.name] = await getJSON('result', { name: r.name });
  $('rcards').innerHTML = list.map((r, i) => {
    const d = results[r.name] || {};
    const bad = d.end && /急停|断开|最长/.test(d.end);
    return `<div class="rcard"><div class="h"><b>${esc(r.name)}</b><span>${d.dry_run ? '试运行' : `加压 · 最大 ${fmt(d.p_cmd_max, 0)} kPa`}</span>`
      + `<span>${fmt(d.duration, 1)} s</span><span>色块 ${d.patch === null || d.patch === undefined ? '—' : pct(d.patch)}</span>`
      + `<span>延迟 ${fmt(d.latency_med, 0)} ms</span>${d.track_err !== null && d.track_err !== undefined ? `<span>跟随误差 ${fmt(d.track_err, 1)} kPa</span>` : ''}`
      + `<span class="end ${bad ? 'bad' : ''}">${esc(d.end || '')}</span></div><canvas id="rc-${i}" height="120"></canvas></div>`;
  }).join('');
  list.forEach((r, i) => drawResult($(`rc-${i}`), results[r.name]));
}

function drawResult(canvas, d) {
  if (!d) return;
  const f = d.frames_ts, o = d.output_ts, yr = d.y_range || [];
  if (d.dry_run || !o.t.length) {
    plotXY(canvas, [{ x: f.t, y: f.y_hat, color: '--s1' }], { refs: [{ v: yr[0] }, { v: yr[1] }], dec: 2, empty: '没有预测（帧被保留到双手都入画）' });
  } else {
    const pmax = d.p_max || 1;
    plotXY(canvas, [{ x: f.t, y: f.u_model, color: '--ref', width: 1.2 }, { x: o.t, y: o.p_cmd.map((v) => v === null ? null : v / pmax), color: '--s1' },
      { x: o.t, y: o.p_meas.map((v) => v === null ? null : v / pmax), color: '--s2' }], { dec: 1, y0: 0, empty: '—' });
  }
}

/* ------------------------------------------------------------------ state */

function update(st) {
  const first = !inited;
  S = st;
  if (first) {
    inited = true;
    initForm(st.params);
    refreshSessions().then(() => {
      const today = sessions.filter((x) => x.date === st.today);       // today's only (CO12-2): newest with a model,
      if (!st.session && today.length && !autoSession) {                // else newest
        autoSession = true;
        const s = today.find((x) => x.models.length) || today[0];
        $('sess-select').value = s.name;
        openSession(s.name);
      }
    });
  }
  if (st.session && st.session !== listedSession) {                    // opened by the evaluation mode (O12)
    listedSession = st.session;
    if (!sessions.some((x) => x.name === st.session)) refreshSessions();
  }
  const p = st.params, live = st.live, cam = st.camera, sta = st.station, m = st.model;
  const mk = `${st.session}|${m ? m.name : ''}|${m ? Object.keys(m.offline_r2 || {}).length : 0}|${st.eval && st.eval.on}`;
  if (mk !== modelsKey) { modelsKey = mk; refreshModels(); }
  const k2 = `${m ? m.name : ''}|${p.method}|${m ? Object.keys(m.offline_r2 || {}).length : 0}`;
  if (k2 !== methodKey) { methodKey = k2; fillMethods(); }
  const idle = st.mode === 'idle', free = idle || st.mode === 'estop';

  // header
  const mode = $('mode');
  mode.textContent = MODE[st.mode] || st.mode;
  mode.className = 'mode ' + st.mode;
  if (!sta) chip('chip-station', '', '气压站：未连接');
  else if (!sta.alive) chip('chip-station', 'bad', `气压站：${sta.port} 断开`);
  else if (sta.standalone) chip('chip-station', 'bad', '气压站：STANDALONE');
  else chip('chip-station', sta.sim ? 'warn' : 'ok', sta.sim ? '气压站：模拟' : `气压站：${sta.port}`);
  const camWarn = cam.running && (cam.fps < 27 || cam.backlog > 5 || cam.dropped > 0);
  chip('chip-camera', !cam.running ? (cam.error ? 'bad' : '') : camWarn ? 'warn' : 'ok', cam.running ? `摄像头：${fmt(cam.fps, 0)} fps` : cam.error ? '摄像头：打不开' : '摄像头：打开中');
  chip('chip-model', m ? (m.reliable === false ? 'warn' : 'ok') : '', m ? `模型：${m.name}` : '模型：未加载');

  // banner
  const ban = $('banner');
  if (st.mode === 'estop') {
    ban.className = 'banner'; ban.hidden = false;
    ban.innerHTML = `急停已触发：${esc(st.estop_reason || '')}（所有阀门已关闭）<button id="btn-reset">解除急停</button>`;
    $('btn-reset').onclick = () => api('reset');
  } else if (sta && sta.standalone) {
    ban.className = 'banner'; ban.hidden = false;
    ban.textContent = '气压站触摸屏处于 STANDALONE 模式：串口命令（包括急停 s）全部无效。请在触摸屏切回 MONITOR，或使用屏幕上的 E-STOP。';
  } else if (!cam.running && cam.error) {
    ban.className = 'banner'; ban.hidden = false; ban.textContent = cam.error;
  } else ban.hidden = true;

  $('kv-session').textContent = st.session || '未打开';
  $('sess-select').disabled = $('btn-open').disabled = $('btn-today').disabled = $('sess-subject').disabled = !free;
  $('model').disabled = $('method').disabled = !free || (st.eval && st.eval.on);   // evaluation: drawn, not chosen
  $('kv-mv').textContent = sta && sta.mv !== null ? `${sta.mv} mV = ${(sta.mv * 0.06 - 100).toFixed(1)} kPa` : (sta ? '关' : '—');
  $('kv-meas').textContent = sta && sta.measured !== null && sta.measured_age !== null && sta.measured_age < 1 ? `${sta.measured.toFixed(1)} kPa` : '—';

  Camera.show(st, free);
  Colours.show(st, free);
  showWrist(st, free);
  showModel(st);
  showEval(st, free);
  showTest(st, idle);
  videoOverlay(st, p.a_wrist === 'colour' ? '色块' : (p.a_hand === 'L' ? '左' : '右'));
  checks(st);

  // trial / test
  const tr = st.trial;
  $('btn-start').textContent = p.dry_run ? '开始试运行' : '开始控制（加压）';
  $('btn-start').disabled = !idle;
  $('btn-stop').disabled = !['trial', 'countdown'].includes(st.mode);
  $('btn-test-start').disabled = !idle;
  $('btn-test-stop').disabled = st.mode !== 'test';
  $('btn-mark').disabled = st.mode !== 'trial';
  $('ov-mode').innerHTML = st.mode === 'idle' ? '' : `<span class="tag">${MODE[st.mode]}${tr ? ` · #${tr.n} ${tr.method}` : ''}${st.test ? ` · ${st.test.label}` : ''}</span>`;
  $('ov-wait').hidden = !(st.mode === 'trial' && live.waiting);
  $('trialbar').textContent = tr ? `trial #${tr.n} · ${tr.method}${tr.output ? '' : '（不加压）'} · ${fmt(tr.elapsed, 1, ' s')} · ${tr.frames} 帧`
    + (tr.recording ? ` · 记录 → ${st.session}/${tr.folder}` : ' · 不记录') + (live.lost ? ' · 双手丢失' : '')
    : st.test ? `手套测试 ${st.test.label} · ${fmt(st.test.elapsed, 1, ' s')} · 记录 → ${st.session}/${st.test.folder}` : (st.session ? `会话 ${st.session}` : '—');

  // tiles
  $('t-y').textContent = fmt(live.y, 3);
  $('t-u').textContent = fmt(live.u, 2);
  $('t-u-bar').style.width = `${Math.round((live.u || 0) * 100)}%`;
  $('t-p').textContent = fmt(live.p_cmd, 1, ' kPa');
  $('t-m').textContent = $('kv-meas').textContent;
  $('t-lat').textContent = live.latency_ms ? `${Math.round(live.latency_ms)} ms` : '—';
  const post = live.post, box = $('post');
  box.innerHTML = post && post.length ? post.map((v, i) => `<div class="bar"><div style="height:${Math.max(1, v * 100)}%"></div><span>${i + 1}</span></div>`).join('')
    : '<span class="hint">只在 Staged 方法的 trial 中显示</span>';
  $('prog-bar').style.width = `${Math.round((live.progress || 0) * 100)}%`;
  $('prog-v').textContent = fmt(live.progress, 2);

  const ls = st.last_summary;
  if (ls && ls.name !== lastName) { lastName = ls.name; setTimeout(refreshResults, 300); }
  if (st.session !== resultsSession) { resultsSession = st.session; results = {}; refreshResults(); }
  renderLogs(st.logs);

  for (const s of st.samples) { buf.t.push(s.t); buf.y.push(s.y); buf.pc.push(s.p_cmd); buf.pm.push(s.p_meas); }
  const cut = buf.t.length ? buf.t[buf.t.length - 1] - WINDOW_S : 0;
  let i = 0;
  while (i < buf.t.length && buf.t[i] < cut) i++;
  if (i) for (const k in buf) buf[k].splice(0, i);
}

function startTrial() {
  if (!S) return;
  const p = S.params, dry = $('dry_run').checked;
  if (!dry && p.confirm && !confirm(`将向出气口 ${S.outlet} 加压：最大 ${p.p_max} kPa，方法 ${p.method}，`
    + `${p.task}，a 手 = ${handName(p.a_hand)}。确认开始？`)) return;
  api('start', { dry_run: dry, notes: $('notes').value, record: $('record').checked, record_video: $('record_video').checked });
}

/* ------------------------------------------------------------------ rolling charts */

function drawChart(canvas, series, opts) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight || Number(canvas.getAttribute('height'));
  if (!w) return;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const L = 44, R = 8, T = 8, B = 20, pw = w - L - R, ph = h - T - B;
  const t1 = buf.t.length ? buf.t[buf.t.length - 1] : 0, t0 = t1 - WINDOW_S;
  let [lo, hi] = opts.range;
  for (const s of series) for (const v of s.data) if (v !== null && v !== undefined) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (const r of opts.refs) if (r.v !== null && r.v !== undefined) { lo = Math.min(lo, r.v); hi = Math.max(hi, r.v); }
  const pad = (hi - lo) * 0.08 || 0.5; lo -= opts.zeroFloor ? 0 : pad; hi += pad;
  if (opts.zeroFloor) lo = Math.min(lo, 0);
  const X = (t) => L + ((t - t0) / WINDOW_S) * pw, Y = (v) => T + (1 - (v - lo) / (hi - lo)) * ph;
  g.strokeStyle = css('--line'); g.fillStyle = css('--ink-3'); g.lineWidth = 1; g.font = '11px ui-monospace, Consolas, monospace';
  g.textAlign = 'right'; g.textBaseline = 'middle';
  for (let k = 0; k <= 4; k++) {
    const v = lo + (hi - lo) * k / 4, y = Y(v);
    g.beginPath(); g.moveTo(L, y); g.lineTo(L + pw, y); g.stroke();
    g.fillText(v.toFixed(opts.dec), L - 6, y);
  }
  g.textAlign = 'center'; g.textBaseline = 'top';
  for (let s = 0; s <= WINDOW_S; s += 5) g.fillText(s === WINDOW_S ? '现在' : `-${WINDOW_S - s}s`, X(t0 + s), T + ph + 5);
  for (const r of opts.refs) {
    if (r.v === null || r.v === undefined) continue;
    g.strokeStyle = css(r.color); g.setLineDash([5, 4]); g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(L, Y(r.v)); g.lineTo(L + pw, Y(r.v)); g.stroke();
    g.setLineDash([]);
  }
  for (const s of series) {
    g.strokeStyle = css(s.color); g.lineWidth = 2; g.lineJoin = 'round';
    g.beginPath();
    let pen = false;
    for (let k = 0; k < buf.t.length; k++) {
      const v = s.data[k];
      if (v === null || v === undefined) { pen = false; continue; }
      const x = X(buf.t[k]), y = Y(v);
      if (pen) g.lineTo(x, y); else g.moveTo(x, y);
      pen = true;
    }
    g.stroke();
  }
}

function frame() {
  if (S) {
    drawChart($('ch-y'), [{ data: buf.y, color: '--s1' }],
      { range: [S.y_range[0] ?? 0, S.y_range[1] ?? 1], refs: [{ v: S.y_range[0], color: '--ref' }, { v: S.y_range[1], color: '--ref' }], dec: 2 });
    drawChart($('ch-p'), [{ data: buf.pc, color: '--s1' }, { data: buf.pm, color: '--s2' }],
      { range: [0, S.params.p_max * 1.1], refs: [{ v: S.params.p_max, color: '--crit' }], dec: 0, zeroFloor: true });
  }
  setTimeout(() => requestAnimationFrame(frame), 50);
}

/* ------------------------------------------------------------------ boot */

navBar('control');
bindInputs();
Camera.bind();
Colours.bind();
bindVideo();
$('btn-open').onclick = () => openSession($('sess-select').value);
$('btn-today').onclick = openToday;
$('btn-ports').onclick = refreshPorts;
$('btn-connect').onclick = () => api('connect', { port: $('port').value });
$('btn-disconnect').onclick = () => api('disconnect');
$('btn-ping').onclick = () => api('ping');
$('adc').onchange = () => api('adc', { on: $('adc').checked });
$('btn-start').onclick = startTrial;
$('btn-stop').onclick = () => api('stop');
$('btn-mark').onclick = () => { api('mark', { label: $('mark-label').value }); $('mark-label').value = ''; };
$('btn-test-start').onclick = () => {                                   // glove test (O13)
  const p = S.params, f = testForm();
  if (p.confirm && !confirm(`手套测试（${TEST_LABEL[f.kind]}）将向出气口 ${S.outlet} 加压，最高 ${f.hi} kPa（p_max ${p.p_max} kPa），`
    + `记录到${S.session ? `会话 ${S.session}` : `今天的 ${S.today}_${S.eval_subject}`}。继续？`)) return;
  const body = { test_kind: f.kind, test_hi: f.hi, test_adc_hz: f.adc };
  if (f.kind !== 'manual') Object.assign(body, { test_lo: f.lo, test_period: Number($('test_period').value), test_cycles: f.cycles,
    test_periods: $('test_periods').value });
  api('test_start', body);
};
$('btn-test-stop').onclick = () => api('test_stop');
$('estop').onclick = () => api('estop', { reason: '按钮' });
document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape') { ev.preventDefault(); api('estop', { reason: 'Esc 键' }); return; }
  if (ev.code !== 'Space' || ev.repeat) return;
  const t = ev.target;
  if (t && (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable)) return;
  ev.preventDefault();
  if (!S) return;
  if (['countdown', 'trial'].includes(S.mode)) api('stop');
  else if (S.mode === 'idle') startTrial();
});
document.addEventListener('keyup', (ev) => { if (ev.code === 'Space' && ev.target && ev.target.tagName === 'BUTTON') ev.preventDefault(); });
refreshPorts();
connectEvents(update, () => { chip('chip-station', 'bad', '页面后台已断开'); $('mode').textContent = '离线'; });
startHeartbeat();
requestAnimationFrame(frame);

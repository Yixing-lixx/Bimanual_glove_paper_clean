'use strict';
/* ② Training page (glove_console/train.py): pick collection trials of any sessions, train, look at the results. */

const LEARNED = ['Direct-Linear', 'Staged-T-Linear', 'Staged-rel-Linear', 'Direct-GMR', 'Staged-T-GMR', 'Staged-rel-GMR',
  'Direct-GB', 'Direct-LSTM'];
const V = { source: 'session', task: 'bp', a_hand: 'R', checked: new Set(), paper: null };
let S = null, sessions = [], rows = [], result = null, curves = {}, lastStage = null, lastModel = null, trialsKey = null;

const mineGroup = (s) => (s.groups || []).find((g) => g.task === V.task && g.a_hand === V.a_hand);
const usable = (r) => r.use && r.has_landmarks;

/* ------------------------------------------------------------------ data */

async function refreshSessions() {
  sessions = (await getJSON('sessions')) || [];
  const have = sessions.filter((s) => mineGroup(s));
  for (const n of [...V.checked]) if (!have.some((s) => s.name === n)) V.checked.delete(n);
  if (!V.checked.size && have.length) V.checked.add(have[0].name);   // newest
  $('sesslist').innerHTML = have.length ? have.map((s) => {
    const g = mineGroup(s);
    const m = (s.models || []).find((x) => x.task === V.task && x.a_hand === V.a_hand);
    return `<label><input type="checkbox" data-s="${esc(s.name)}" ${V.checked.has(s.name) ? 'checked' : ''}>`
      + `<span>${esc(s.name)}${m ? ' · 已有模型' : ''}</span><small>${g.use}/${g.n} 可用 · 色块 ${g.patch}</small></label>`;
  }).join('') : `<div class="none">没有 ${V.task}（a = ${handName(V.a_hand)}）的采集 trial。先在采集页录。</div>`;
  for (const cb of $('sesslist').querySelectorAll('input')) cb.onchange = () => {
    if (cb.checked) V.checked.add(cb.dataset.s); else V.checked.delete(cb.dataset.s);
    fillOut(); refreshTrials();
  };
  fillOut();
  refreshTrials();
}

function fillOut() {
  const sel = $('out_session'), cur = sel.value;
  const names = [...V.checked].sort().reverse();
  sel.innerHTML = '';
  if (!names.length) sel.add(new Option('— 先勾选会话 —', ''));
  for (const n of names) sel.add(new Option(n, n));
  sel.value = names.includes(cur) ? cur : (names[0] || '');
  loadResult();
}

async function refreshTrials() {
  const key = [...V.checked].sort().join('|') + `|${V.task}|${V.a_hand}`;
  trialsKey = key;
  const all = [];
  for (const s of [...V.checked].sort()) {
    const r = (await getJSON('trials', { session: s })) || [];
    for (const x of r) if (x.task === V.task && x.a_hand === V.a_hand) all.push({ ...x, session: s });
  }
  if (trialsKey !== key) return;                                     // a newer request
  rows = all;
  renderTrials();
  loadCurves();
}

async function loadCurves() {
  for (const r of rows) {
    const k = `${r.session}/${r.name}`;
    if (!curves[k] && r.has_landmarks) curves[k] = await getJSON('curve', { session: r.session, name: r.name });
  }
  drawCurves();
}

async function loadResult() {
  let q;
  if (V.source === 'paper') {
    if (!V.paper) { result = null; renderResult(); return; }
    q = { kind: 'paper', ...V.paper };
  } else {
    const out = $('out_session').value;
    if (!out) { result = null; renderResult(); return; }
    q = { kind: 'session', source: out, task: V.task, a_hand: V.a_hand };
  }
  result = await getJSON('result', q);
  renderResult();
}

async function refreshPaper() {
  const units = (await getJSON('paper_units')) || [];
  const sel = $('paper-unit');
  sel.innerHTML = '';
  for (const u of units) sel.add(new Option(`${u.source} · ${u.task} · a = ${handName(u.a_hand)}${u.deployed ? '' : '（未构建部署模型）'}`, JSON.stringify(u)));
  if (units.length) { sel.selectedIndex = 0; V.paper = units[0]; }
  showPaperMsg();
  if (V.source === 'paper') loadResult();
}

function showPaperMsg() {
  const u = V.paper;
  $('btn-paper-build').disabled = !u || u.deployed;
  $('paper-msg').textContent = !u ? '没有论文结果（out/s7/pred）' : u.deployed ? '部署模型已存在，控制页可选' : '还没有部署模型';
}

/* ------------------------------------------------------------------ render */

function renderTrials() {
  const lo = (v, th) => (v !== null && v !== undefined && v < th) ? ' bad' : '';
  let h = '<tr><th>用于训练</th><th>会话</th><th>#</th><th>方式</th><th>时长 s</th><th>c 检出</th><th>a 检出</th><th>色块</th><th>y 5–95%</th><th>问题</th></tr>';
  rows.forEach((r, i) => {
    const probs = [...r.problems];
    if (r.short) probs.push('不到中位时长一半（训练时去掉）');
    if (!r.has_landmarks) probs.push('没有关键点文件');
    h += `<tr class="${r.use ? '' : 'off'}"><td class="use"><input type="checkbox" data-i="${i}" ${r.use ? 'checked' : ''}></td>`
      + `<td>${esc(r.session)}</td><td>${r.n}</td><td>${r.patch_worn ? '色块' : '裸手'}</td><td>${fmt(r.duration, 1)}</td>`
      + `<td class="${lo(r.det_c, 0.8)}">${pct(r.det_c)}</td><td class="${lo(r.det_a, 0.8)}">${pct(r.det_a)}</td>`
      + `<td class="${r.patch_worn ? lo(r.patch, 0.3) : ''}">${r.patch_worn ? pct(r.patch) : '—'}</td>`
      + `<td>${r.y_p5 !== null && r.y_p5 !== undefined ? `${fmt(r.y_p5, 2)}–${fmt(r.y_p95, 2)}` : '—'}</td>`
      + `<td class="prob">${esc(probs.join('；'))}${r.warnings.length ? `<span class="warnnote">${probs.length ? '；' : ''}${esc(r.warnings.join('；'))}</span>` : ''}</td></tr>`;
  });
  if (!rows.length) h += '<tr class="empty"><td colspan="10">没有 trial：在左栏勾选会话</td></tr>';
  $('trials').innerHTML = h;
  for (const cb of $('trials').querySelectorAll('input[type=checkbox]')) cb.onchange = () => {
    const r = rows[Number(cb.dataset.i)];
    api('trial_use', { session: r.session, name: r.name, use: cb.checked }).then((j) => { if (j.ok) r.use = cb.checked; renderTrials(); drawCurves(); showChecks(); });
  };
  const use = rows.filter(usable);
  $('trial-sum').textContent = rows.length ? `${use.length} / ${rows.length} 个用于训练 · 带色块 ${use.filter((r) => r.patch_worn && (r.patch ?? 0) >= 0.3).length}` : '';
  showChecks();
}

function drawCurves() {
  const series = [];
  rows.filter(usable).forEach((r, i) => {
    const c = curves[`${r.session}/${r.name}`];
    if (!c || !c.t.length) return;
    const T = c.t[c.t.length - 1] || 1;
    series.push({ x: c.t.map((t) => t / T), y: c.y, raw: TRACE[i % TRACE.length], width: 1.4, alpha: 0.85 });
  });
  plotXY($('ch-curves'), series, { xlabel: '归一化时间（0 = 开始，1 = 结束）', dec: 2, xdec: 2, empty: '勾选的 trial 的 y 曲线会显示在这里' });
}

function showChecks() {
  if (!S) return;
  const st = S.state || {}, use = rows.filter(usable), need = S.min_trials;
  const patch = use.filter((r) => r.patch_worn && (r.patch ?? 0) >= 0.3).length;
  let h = li(use.length >= need ? 'ok' : 'bad', `用于训练的 trial：${use.length} 个（至少 ${need} 个）`);
  const ai = $('a_input').value;
  if (ai === 'auto') h += li(patch >= need ? 'ok' : 'warn', patch >= need ? `${patch} 个带色块 → a 手腕输入用色块（和戴手套时一样）` : `带色块的只有 ${patch} 个 → 用 MediaPipe 腕点；控制时色块直接当腕点（有固定偏差）`);
  else if (ai === 'colour') h += li(patch >= need ? 'ok' : 'bad', `带色块的 trial：${patch} 个（至少 ${need} 个）`);
  else h += li('warn', 'a 手腕用 MediaPipe 腕点：控制时色块直接当腕点（有固定偏差）');
  if (V.checked.size > 1) h += li('', `${V.checked.size} 个会话的 trial 一起训练`);
  const out = $('out_session').value, s = sessions.find((x) => x.name === out);
  if (s && (s.models || []).some((m) => m.task === V.task && m.a_hand === V.a_hand)) h += li('', `${esc(out)} 已有 ${V.task}_a${V.a_hand} 模型：重新训练时旧模型移到 models/old/`);
  if (!S.pool_ready) h += li('warn', '训练进程还在启动（约 30 s），现在开始会等它们');
  $('checks').innerHTML = h;
  $('btn-train').disabled = st.busy || use.length < need || !out || V.source !== 'session';
}

function renderResult() {
  const rep = result && result.report, loo = result && result.loo;
  const v = $('verdict');
  $('res-title').textContent = V.source === 'paper' ? (V.paper ? `论文 ${V.paper.source} ${V.paper.task} a=${handName(V.paper.a_hand)}` : '')
    : `${$('out_session').value} · ${V.task}_a${V.a_hand}`;
  if (!rep) {
    v.className = 'big-msg warn';
    v.textContent = V.source === 'paper' ? '没有结果' : '这个会话还没有这个任务 / a 手的模型';
    $('r2tab').innerHTML = ''; $('res-kv').innerHTML = '';
    fillLoo(null);
    return;
  }
  const r2 = rep.r2 || {}, rmse = rep.rmse || {};
  if (!Object.keys(r2).length) {
    v.className = 'big-msg warn';
    v.textContent = S && S.state && S.state.busy ? '模型已可用；留一评估进行中…' : '模型已保存，但没有做留一评估（没有 R²）';
  } else if (rep.reliable) {
    v.className = 'big-msg ok';
    v.textContent = `留一 R² 最高：${rep.best}（${fmt(rep.best_r2, 3)}，≥ ${rep.threshold}）。评估时用哪个模型按实验方案在控制页选，不按 R² 自动选`;
  } else {
    v.className = 'big-msg bad';
    v.textContent = `模型不可靠：最好的留一 R² 只有 ${fmt(rep.best_r2, 3)}（< ${rep.threshold}）。建议补采、检查 trial（看上面的 y 曲线），或换 a 手腕输入。`;
  }
  const names = Object.keys(r2).sort((a, b) => r2[b] - r2[a]);
  $('r2tab').innerHTML = names.length ? '<tr><th>方法</th><th>留一 R²</th><th></th><th>RMSE</th></tr>' + names.map((n) =>
    `<tr class="${n === rep.best ? 'best' : ''} ${LEARNED.includes(n) ? '' : 'ref'}"><td>${n}${n === rep.best ? ' · R² 最高' : ''}</td>`
    + `<td class="bar"><div style="width:${Math.max(0, Math.min(1, r2[n])) * 100}%"></div></td><td>${fmt(r2[n], 3)}</td><td>${fmt(rmse[n], 3)}</td></tr>`).join('') : '';
  const wh = rep.wh || [1, 1];
  const offs = rep.wrist_offsets ? Object.entries(rep.wrist_offsets).map(([s, o]) => `${s}: (${fmt(o[0] * wh[0], 0)}, ${fmt(o[1] * wh[1], 0)}) px`).join('；') : '';
  const kv = V.source === 'paper' ? [
    ['trial 数', rep.n_trials], ['部署模型', rep.deployed ? '已构建（控制页可选）' : '未构建'], ['a 手腕输入', 'MediaPipe 腕点'],
  ] : [
    ['文件', `glove_sessions/${rep.session}/models/${rep.task}_a${rep.a_hand}.pkl`], ['拟合时间', rep.fitted],
    ['trial 数', `${rep.n_trials}（来自 ${(rep.sessions || []).join('、')}）`],
    ['a 手腕输入', rep.a_input === 'colour' ? `色块 · 偏移 ${offs} · 色块检出 ${pct(rep.patch_rate)}` : 'MediaPipe 腕点'],
    ['k（阶段数）', rep.k ?? '—'],
    ['Direct-LSTM', rep.lstm ? `从 ${rep.lstm.pretrained} 的 T10 预训练权重微调（n* ${rep.lstm.n_star.join(' / ')}，${rep.lstm.dev === 'cuda' ? 'GPU' : 'CPU'}，${fmt(rep.lstm.seconds, 0)} s）`
      : (rep.t_model && !rep.t_lstm ? '训练中或没有（缺 T10 权重时没有）' : '没有')],
    ['y 范围（5–95%）', rep.y_range ? `${fmt(rep.y_range[0], 3)} – ${fmt(rep.y_range[1], 3)}` : '—'],
    ['耗时', rep.t_total ? `模型 ${fmt(rep.t_model, 0)} s 可用 · 共 ${fmt(rep.t_total, 0)} s` : rep.t_model ? `模型 ${fmt(rep.t_model, 0)} s` : '—'],
    ['未使用', (rep.dropped || []).length ? rep.dropped.map((d) => `${d[0]}（${d[1]}）`).join('；') : '无'],
  ];
  $('res-kv').innerHTML = kv.map(([a, b]) => `<dt>${a}</dt><dd>${esc(b)}</dd>`).join('');
  fillLoo(loo, rep.best);
}

function fillLoo(loo, best) {
  const ts = $('loo-trial'), ms = $('loo-method');
  const curT = ts.value, curM = ms.value;
  ts.innerHTML = ''; ms.innerHTML = '';
  if (!loo || !loo.trials.length) { drawLoo(); return; }
  loo.trials.forEach((t, i) => ts.add(new Option(t.tid, String(i))));
  for (const m of loo.methods) ms.add(new Option(m + (m === best ? '（R² 最高）' : ''), m));
  ts.value = [...ts.options].some((o) => o.value === curT) ? curT : '0';
  ms.value = [...ms.options].some((o) => o.value === curM) ? curM : (best || loo.methods[0]);
  drawLoo();
}

function drawLoo() {
  const loo = result && result.loo, i = Number($('loo-trial').value), m = $('loo-method').value;
  const t = loo && loo.trials[i];
  if (!t) { plotXY($('ch-loo'), [], { empty: '训练并做留一评估后显示' }); $('loo-r2').textContent = ''; return; }
  const x = t.frames.map((f) => f / 30);
  const series = [{ x, y: t.y, raw: css('--ink'), width: 2, gap: 0.2 }, { x, y: t.pred[m], color: '--s1', gap: 0.2 }];
  plotXY($('ch-loo'), series, { xlabel: '时间（s）', dec: 2 });
  const y = t.y, p = t.pred[m], mean = y.reduce((a, b) => a + b, 0) / y.length;
  const sse = y.reduce((a, v, k) => a + (v - p[k]) ** 2, 0), sst = y.reduce((a, v) => a + (v - mean) ** 2, 0);
  $('loo-r2').textContent = `这个 trial：R² ${fmt(1 - sse / sst, 2)}（单个 trial 的 R² 波动大，看上面的合并 R²）`;
}

/* ------------------------------------------------------------------ state */

function update(st) {
  S = st;
  const t = st.state || {};
  chip('chip-pool', st.pool_ready ? 'ok' : 'warn', st.pool_ready ? `训练进程：${st.workers} 个就绪` : '训练进程：启动中');
  const mode = $('mode');
  mode.textContent = t.busy ? '训练中' : t.stage === 'error' ? '失败' : '空闲';
  mode.className = 'mode ' + (t.busy ? 'trial' : t.stage === 'error' ? 'estop' : 'idle');
  const order = ['prep', 'fit', 'loo', 'done'], k = order.indexOf(t.stage);
  for (const el of $('stages').querySelectorAll('li')) {
    const i = order.indexOf(el.dataset.s);
    el.className = t.stage === 'error' || !t.stage ? '' : i < k ? 'done' : i === k ? 'on' : '';
  }
  const pctv = !t.stage || t.stage === 'error' ? 0 : t.stage === 'done' ? 100 : t.stage === 'prep' ? 8 : t.stage === 'fit' ? 25 : Math.round(40 + 60 * (t.n ? t.done / t.n : 0));
  $('bar').style.width = `${pctv}%`;
  const el = t.t0 ? ((t.t1 || Date.now() / 1000) - t.t0) : null;
  $('train-msg').textContent = t.busy ? `${{ prep: '准备数据、选 k', fit: '拟合模型', loo: `留一评估 ${t.done}/${t.n}` }[t.stage] || ''} · ${fmt(el, 0)} s` + (t.model ? ' · 模型已可用（控制页可以加载）' : '')
    : t.stage === 'done' ? `完成：${t.session} ${t.task}_a${t.a_hand}，${fmt(el, 0)} s` + (t.t_model ? `（模型 ${fmt(t.t_model - t.t0, 0)} s 时可用）` : '')
    : t.stage === 'error' ? `失败：${t.msg}` : '';
  for (const id of ['a_input', 'loo', 'out_session']) $(id).disabled = !!t.busy;
  if (t.stage !== lastStage || t.model !== lastModel) {                // model saved / evaluation done: reload
    const reload = (t.model && t.model !== lastModel) || (t.stage === 'done' && lastStage && lastStage !== 'done');
    lastStage = t.stage; lastModel = t.model;
    if (reload && t.session === $('out_session').value) { loadResult(); refreshSessions(); }
  }
  showChecks();
  renderLogs(st.logs);
}

function startTrain() {
  const use = rows.filter(usable), out = $('out_session').value;
  const s = sessions.find((x) => x.name === out);
  if (s && (s.models || []).some((m) => m.task === V.task && m.a_hand === V.a_hand)
    && !confirm(`${out} 已有 ${V.task}_a${V.a_hand} 模型。重新训练：旧模型移到 models/old/。继续？`)) return;
  api('train', { trials: use.map((r) => [r.session, r.name]), task: V.task, a_hand: V.a_hand, out_session: out,
    a_input: $('a_input').value, loo: $('loo').checked });
}

function setSource(v) {
  V.source = v;
  setSeg('source', v);
  $('src-session').hidden = v !== 'session';
  $('src-paper').hidden = v !== 'paper';
  $('train-card').hidden = v !== 'session';
  if (v === 'paper' && !$('paper-unit').options.length) refreshPaper(); else loadResult();
}

navBar('train');
bindSeg('source', setSource);
bindSeg('task', (v) => { V.task = v; refreshSessions(); });
bindSeg('a_hand', (v) => { V.a_hand = v; refreshSessions(); });
setSeg('source', V.source); setSeg('task', V.task); setSeg('a_hand', V.a_hand);
$('out_session').onchange = () => { loadResult(); showChecks(); };
$('a_input').onchange = showChecks;
$('paper-unit').onchange = () => { V.paper = JSON.parse($('paper-unit').value); showPaperMsg(); loadResult(); };
$('btn-paper-build').onclick = async () => {
  $('btn-paper-build').disabled = true; $('paper-msg').textContent = '构建中（约 1 分钟）…';
  const j = await api('paper_build', V.paper);
  if (j.ok) { V.paper.deployed = true; toast('部署模型已构建'); }
  refreshPaper();
};
$('btn-train').onclick = startTrain;
$('loo-trial').onchange = drawLoo;
$('loo-method').onchange = drawLoo;
window.addEventListener('resize', () => { drawCurves(); drawLoo(); });
connectEvents(update, () => { chip('chip-pool', 'bad', '页面后台已断开'); $('mode').textContent = '离线'; });
refreshSessions();

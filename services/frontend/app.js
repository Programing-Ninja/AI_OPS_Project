const API = localStorage.getItem('coneops_api') || (location.protocol === 'https:' ? `${location.origin}/api` : `${location.protocol}//${location.hostname}:8000`);  // HTTPS: same-origin proxy
const host = `${location.protocol}//${location.hostname}`;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fmt = (x, d = 3) => (typeof x === 'number' ? x.toFixed(d) : '–');

async function api(path, opts) {
  const r = await fetch(API + path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error ? `${body.error.code}: ${body.error.message} (request ${body.error.request_id})` : `HTTP ${r.status}`);
  return body;
}

document.querySelectorAll('nav button').forEach((b) => b.onclick = () => {
  document.querySelectorAll('nav button, .tab').forEach((e) => e.classList.remove('active'));
  b.classList.add('active'); $(b.dataset.tab).classList.add('active'); history.replaceState(null, '', '#' + b.dataset.tab);
  ({ pipeline: loadPipeline, models: loadModels, monitor: loadMonitor })[b.dataset.tab]?.();
});

async function health() {
  try {
    const h = await api('/health');
    $('health').textContent = `${h.status} · model v${h.model_version ?? '?'} · jetson ${h.backends.jetson}`;
    $('health').className = 'pill ' + (h.status === 'ok' ? 'ok' : 'bad');
  } catch (e) { $('health').textContent = 'gateway unreachable'; $('health').className = 'pill bad'; }
}

let lastFile = null, frames = [], runId = 0;  // runId: a newer upload cancels an in-flight video
const busy = (on, msg = 'Detecting…') => { $('busy').hidden = !on; $('busymsg').textContent = msg; };

async function predict(blob, name) {
  const fd = new FormData(); fd.append('file', blob, name);
  return api(`/predict?annotate=true&conf=${$('conf').value}&backend=${$('backend').value}`, { method: 'POST', body: fd });
}

function show(d, label = '') {
  $('overlay').src = 'data:image/jpeg;base64,' + d.overlay_b64;
  $('summary').innerHTML = `
    <div>${label ? `<b>${label}</b><br>` : ''}<b>${d.detections.length}</b> cones<br>${Object.entries(d.counts).map(([k, v], i) => `<span class="c${i}">${k}</span>: ${v}`).join('<br>')}</div>
    <div>Latency: <b>${d.latency_ms.total} ms</b> total<br>backend ${d.latency_ms.backend} ms · model ${d.latency_ms.infer ?? '–'} ms</div>
    <div>Model v${esc(d.model_version)} on <b>${esc(d.backend)}</b><br>${d.image.width}×${d.image.height}</div>
    <div>Drift: ${d.drift ? `max PSI ${fmt(d.drift.max_psi)} ${d.drift.alert ? '⚠ alert' : 'ok'}` : 'warming up'}</div>`;
}

async function detectVideo(file, my) {
  const v = document.createElement('video');
  v.muted = true; v.src = URL.createObjectURL(file);
  await new Promise((ok, bad) => { v.onloadeddata = ok; v.onerror = () => bad(new Error('this video format cannot be decoded by the browser')); });
  const step = +$('every').value, n = Math.min(40, Math.floor(v.duration / step) + 1);
  const c = Object.assign(document.createElement('canvas'), { width: v.videoWidth, height: v.videoHeight });
  frames = []; $('strip').innerHTML = '';
  for (let i = 0; i < n; i++) {
    if (my !== runId) return;
    busy(true, `Frame ${i + 1} / ${n}…`);
    v.currentTime = i * step;
    await new Promise((r) => { v.onseeked = r; });
    c.getContext('2d').drawImage(v, 0, 0);
    const d = await predict(await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.92)), `frame${i}.jpg`);
    if (my !== runId) return;
    frames.push({ t: i * step, d });
    $('strip').insertAdjacentHTML('beforeend', `<figure data-i="${i}"><img src="data:image/jpeg;base64,${d.overlay_b64}"><figcaption>${(i * step).toFixed(1)} s · ${d.detections.length} cones</figcaption></figure>`);
    show(d, `t = ${(i * step).toFixed(1)} s`);
  }
  document.querySelectorAll('#strip figure').forEach((f) => f.onclick = () => { const x = frames[+f.dataset.i]; show(x.d, `t = ${x.t.toFixed(1)} s`); });
  URL.revokeObjectURL(v.src);
}

async function detect(file) {
  if (!file) return;
  lastFile = file; $('err').hidden = true;
  const my = ++runId;
  try {
    if (file.type.startsWith('video/')) await detectVideo(file, my);
    else { busy(true); $('strip').innerHTML = ''; show(await predict(file, file.name)); }
  } catch (e) { if (my === runId) { $('err').textContent = e.message; $('err').hidden = false; } }
  if (my === runId) busy(false);
}

const drop = $('drop');
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('over'); detect(e.dataTransfer.files[0]); };
$('file').onchange = (e) => detect(e.target.files[0]);
$('conf').oninput = () => { $('confv').textContent = $('conf').value; };
$('conf').onchange = $('backend').onchange = () => lastFile && detect(lastFile);

async function loadPipeline(dagOnly = false) {
  if (!dagOnly) loadJobs();
  try {
    const [g, r] = await Promise.all([api('/pipeline/dag'), api('/pipeline/runs?limit=15')]);
    if ($('target').options.length === 1) g.nodes.forEach((n) => $('target').add(new Option(n.id, n.id)));
    const order = g.nodes.map((n) => n.id);
    $('dag').innerHTML = order.map((id) => {
      const n = g.nodes.find((x) => x.id === id);
      const tp = Object.entries(n.throughput).map(([k, v]) => `${fmt(v, 1)} ${k}`).join(', ');
      const from = g.edges.filter((e) => e[1] === id).map((e) => e[0]).join(', ');
      return `<div class="node ${n.status}"><b>${esc(id)}</b><br>${n.status}${n.last_duration_s ? ` · ${fmt(n.last_duration_s, 0)} s` : ''}${tp ? `<br>${tp}` : ''}${from ? `<br><span class="hint">← ${esc(from)}</span>` : ''}</div>`;
    }).join('');
    $('runs').innerHTML = '<tr><th>run</th><th>status</th><th>gate</th><th>started</th><th>duration</th><th>git</th><th>key metrics</th></tr>' + r.runs.map((x) => `<tr><td>${esc(x.name)}</td><td>${x.status}</td><td>${esc(x.tags.gate ?? '–')}</td><td>${new Date(x.start).toLocaleString()}</td><td>${x.duration_s && x.duration_s < 86400 ? x.duration_s + ' s' : '–'}</td><td>${esc(x.tags.git_commit)}</td>
      <td>${['test_fsoco/map50_95', 'test_sim/map50_95', 'val/map50_95', 'metrics_mAP50-95', 'export/infer_p95_ms'].filter((k) => k in x.metrics).map((k) => `${k} ${fmt(x.metrics[k])}`).join(' · ')}</td></tr>`).join('');
  } catch (e) { $('dag').textContent = e.message; }
}

async function loadJobs() {
  try {
    const j = await api('/pipeline/jobs?limit=15');
    const t = (x) => (x ? new Date(x * 1000).toLocaleTimeString() : '–');
    $('jobs').innerHTML = '<tr><th>job</th><th>target</th><th>state</th><th>reason</th><th>queued</th><th>duration</th><th>exit</th></tr>' + j.jobs.map((x) =>
      `<tr class="${x.state}" data-id="${esc(x.id)}"><td>${esc(x.id)}</td><td>${esc(x.target)}${x.force ? ' (forced)' : ''}</td><td>${x.state}</td><td>${esc(x.reason)}</td><td>${t(x.queued)}</td><td>${x.duration_s ?? '–'} s</td><td>${x.exit_code ?? '–'}</td></tr>`).join('');
    document.querySelectorAll('#jobs tr[data-id]').forEach((r) => r.onclick = () => showLog(r.dataset.id));
    if (j.jobs.some((x) => x.state === 'queued' || x.state === 'running')) setTimeout(() => { if ($('pipeline').classList.contains('active')) { loadJobs(); loadPipeline(true); } }, 4000);
  } catch (e) { $('jobs').textContent = e.message; }
}

async function showLog(id) {
  const r = await fetch(`${API}/pipeline/jobs/${encodeURIComponent(id)}/log?tail=120`);
  $('joblog').hidden = false;
  $('joblog').textContent = r.ok ? await r.text() : `no log yet for ${id} (queued, or the worker is not running)`;
}

$('runbtn').onclick = async () => {
  $('runbtn').disabled = true;
  try {
    const job = await api('/pipeline/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ target: $('target').value, force: $('force').checked }) });
    $('runmsg').textContent = `queued ${job.id}`;
    loadJobs();
  } catch (e) { $('runmsg').textContent = e.message; }
  $('runbtn').disabled = false;
};

async function loadModels() {
  try {
    const m = await api('/models');
    $('modeltable').innerHTML = '<tr><th>version</th><th>aliases</th><th>run</th><th>git</th><th>FSOCO mAP50-95</th><th>FSOCO mAP50</th><th>sim mAP50-95</th><th>tiny AP50</th><th>p95 ms</th></tr>' + m.models.map((v) =>
      `<tr><td>v${v.version}</td><td>${v.aliases.map((a) => `<span class="tag">${esc(a)}</span>`).join('')}</td><td>${esc(v.run_name)}</td><td>${esc(v.git_commit)}</td>
      <td>${fmt(v.metrics['test_fsoco/map50_95'])}</td><td>${fmt(v.metrics['test_fsoco/map50'])}</td><td>${fmt(v.metrics['test_sim/map50_95'])}</td><td>${fmt(v.metrics['test_fsoco/ap50_size_tiny'])}</td><td>${fmt(v.metrics['export/infer_p95_ms'], 1)}</td></tr>`).join('');
  } catch (e) { $('modeltable').textContent = e.message; }
}

async function loadMonitor() {
  $('grafana').href = `${host}:3001/d/coneops`; $('prom').href = `${host}:9090/alerts`; $('mlflowui').href = `${host}:5000`;
  if (!$('grafanaframe').src) $('grafanaframe').src = `${host}:3001/d/coneops?kiosk&refresh=5s`;
  try {
    const d = await api('/drift');
    $('drift').innerHTML = `<h3>Input drift vs training data (window ${d.n}/${d.window}, model v${esc(d.reference_version)})</h3><table><tr><th>feature</th><th>PSI</th><th></th></tr>` +
      Object.entries(d.features).map(([k, v]) => `<tr><td>${k}</td><td>${fmt(v)}</td><td style="width:50%"><div class="bar"><i class="${v > d.threshold ? 'hi' : ''}" style="width:${Math.min(100, v / d.threshold * 50)}%"></i></div></td></tr>`).join('') +
      `</table><p>${d.alert ? '⚠ drift above threshold: queued for retraining' : `max PSI ${fmt(d.max_psi)} (alert above ${d.threshold})`}${Object.keys(d.features).length ? '' : ' · need ≥ 30 images to score'}</p>`;
  } catch (e) { $('drift').textContent = e.message; }
}

health(); setInterval(health, 10000);
document.querySelector(`nav button[data-tab="${location.hash.slice(1)}"]`)?.click();

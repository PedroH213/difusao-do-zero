const $ = id => document.getElementById(id);
const palette = {
  blue: '#245b83', rust: '#a65436', grid: '#e3e8e8',
  axis: '#a6b2b8', text: '#596773', ink: '#202b35'
};
let current, noiseData, results, timer = null, request = 0;
const decimal = (n, digits = 4) => n.toLocaleString('pt-BR', {
  minimumFractionDigits: digits, maximumFractionDigits: digits
});

function context(id) {
  const canvas = $(id), rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.font = '11px "Segoe UI", Arial, sans-serif';
  return [ctx, rect.width, rect.height];
}

function scatter(id, data, color, extent = 1.5) {
  const [ctx, w, h] = context(id);
  const size = Math.max(20, Math.min(w - 48, h - 32));
  const left = (w - size) / 2 + 5, top = (h - size) / 2 - 4;
  const scale = size / (2 * extent);
  const px = x => left + (x + extent) * scale;
  const py = y => top + (extent - y) * scale;
  ctx.lineWidth = 1;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (let i = -2; i <= 2; i++) {
    const v = i * extent / 2;
    ctx.strokeStyle = i === 0 ? palette.axis : palette.grid;
    ctx.beginPath();
    ctx.moveTo(px(v), top); ctx.lineTo(px(v), top + size);
    ctx.moveTo(left, py(v)); ctx.lineTo(left + size, py(v)); ctx.stroke();
    ctx.fillStyle = palette.text;
    const label = Number(v.toFixed(2)).toString().replace('.', ',');
    ctx.fillText(label, px(v), top + size + 12);
    ctx.textAlign = 'right';
    ctx.fillText(label, left - 6, py(v));
    ctx.textAlign = 'center';
  }
  ctx.strokeStyle = palette.axis;
  ctx.strokeRect(left, top, size, size);
  ctx.save();
  ctx.beginPath(); ctx.rect(left, top, size, size); ctx.clip();
  ctx.fillStyle = color; ctx.globalAlpha = 0.78;
  ctx.beginPath();
  for (const [x, y] of data || []) {
    const cx = px(x), cy = py(y);
    ctx.moveTo(cx + 2, cy); ctx.arc(cx, cy, 2, 0, Math.PI * 2);
  }
  ctx.fill(); ctx.restore();
}

function lossPlot() {
  const [ctx, w, h] = context('loss');
  if (!current) return;
  const a = current.loss, max = Math.max(...a) * 1.08 || 1;
  const left = 43, right = w - 12, top = 12, bottom = h - 27;
  const px = i => left + (right - left) * i / Math.max(1, a.length - 1);
  const py = v => bottom - (bottom - top) * v / max;
  ctx.textBaseline = 'middle'; ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = max * i / 4, y = py(v);
    ctx.strokeStyle = palette.grid;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    ctx.fillStyle = palette.text; ctx.fillText(decimal(v, 2), left - 7, y);
  }
  ctx.strokeStyle = palette.blue; ctx.lineWidth = 1.7;
  ctx.beginPath();
  a.forEach((v, i) => i ? ctx.lineTo(px(i), py(v)) : ctx.moveTo(px(i), py(v)));
  ctx.stroke();
  const index = Math.max(0, Number($('epoch').value) - 1);
  ctx.fillStyle = palette.rust;
  ctx.beginPath(); ctx.arc(px(index), py(a[index]), 3.5, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = palette.text; ctx.textAlign = 'left'; ctx.fillText('1', left, h - 10);
  ctx.textAlign = 'right'; ctx.fillText(String(a.length), right, h - 10);
}

function renderNoise() {
  if (!noiseData) return;
  const t = Number($('noiseStep').value);
  $('noiseLabel').textContent = t;
  const data = noiseData[$('schedule').value].frames[t];
  scatter('noise', data, palette.blue, 1.5 + 2 * t / 99);
}

function render() {
  if (!current) return;
  const snap = current.snapshots.find(s => s.epoch === Number($('epoch').value))
    || current.snapshots[0];
  const step = Number($('step').value);
  $('stepLabel').textContent = step + ' / 100';
  scatter('generated', snap.frames[step], palette.blue, 1.5 + 2 * (1 - step / 100));
  scatter('real', current.real, palette.rust);
  lossPlot();
  $('status').textContent = 'Chamfer ' + decimal(snap.chamfer)
    + ' · Erro ' + decimal(current.loss[snap.epoch - 1]);
  renderNoise();
}

function stop() {
  if (timer !== null) clearInterval(timer);
  timer = null;
  $('play').textContent = '▶  Reproduzir';
}

async function load() {
  stop();
  const token = ++request;
  $('status').textContent = 'Carregando dados…';
  $('play').disabled = true;
  $('epoch').disabled = true;
  renderNoise();
  try {
    const response = await fetch('data/' + $('schedule').value + '-' + $('seed').value + '.json');
    if (!response.ok) throw Error('Dados indisponíveis');
    const data = await response.json();
    if (token !== request) return;
    current = data;
    const previous = $('epoch').value;
    $('epoch').replaceChildren(...data.snapshots.map(s => new Option(s.epoch, s.epoch)));
    $('epoch').value = data.snapshots.some(s => String(s.epoch) === previous)
      ? previous : String(data.snapshots.at(-1).epoch);
    $('play').disabled = false;
    $('epoch').disabled = false;
    render();
  } catch (error) {
    if (token !== request) return;
    current = null;
    $('status').textContent = 'Falha ao carregar os dados. Tente selecionar o calendário novamente.';
    $('epoch').disabled = false;
  }
}

function summary() {
  if (!results) return;
  const root = $('results');
  root.replaceChildren();
  const table = document.createElement('table');
  table.setAttribute('aria-label', 'Distância de Chamfer por calendário e semente');
  const head = table.createTHead().insertRow();
  for (const label of ['Calendário', 'S0', 'S1', 'S2', 'Média']) {
    const th = document.createElement('th');
    th.scope = 'col'; th.textContent = label; head.append(th);
  }
  const groups = ['linear', 'cosine'].map(schedule => {
    const values = results.filter(r => r.schedule === schedule)
      .sort((a, b) => a.seed - b.seed).map(r => r.chamfer);
    return {schedule, values, mean: values.reduce((a, b) => a + b, 0) / values.length};
  });
  const max = Math.max(...groups.map(g => g.mean));
  const body = table.createTBody();
  for (const group of groups) {
    const row = body.insertRow();
    const name = row.insertCell();
    name.textContent = group.schedule === 'linear' ? 'Linear' : 'Cosseno';
    for (const value of [...group.values, group.mean]) row.insertCell().textContent = decimal(value);
  }
  root.append(table);
  const bars = document.createElement('div');
  bars.className = 'mean-bars';
  for (const group of groups) {
    const row = document.createElement('div');
    row.className = 'mean-row';
    const label = document.createElement('span');
    label.textContent = group.schedule === 'linear' ? 'Linear' : 'Cosseno';
    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill ' + group.schedule;
    fill.style.width = 100 * group.mean / max + '%';
    track.append(fill); row.append(label, track); bars.append(row);
  }
  root.append(bars);
}

$('schedule').onchange = load;
$('seed').onchange = load;
$('epoch').onchange = () => { stop(); render(); };
$('step').oninput = () => { stop(); render(); };
$('noiseStep').oninput = renderNoise;
$('play').onclick = () => {
  if (timer !== null) { stop(); return; }
  if (!current) return;
  if (Number($('step').value) >= 100) $('step').value = 0;
  $('play').textContent = 'Ⅱ  Pausar';
  timer = setInterval(() => {
    const t = Number($('step').value) + 1;
    $('step').value = Math.min(100, t);
    render();
    if (t >= 100) stop();
  }, 80);
};
window.addEventListener('resize', render);
fetch('data/noise.json').then(r => r.json()).then(n => { noiseData = n; renderNoise(); }).catch(() => {});
fetch('data/results.json').then(r => r.json()).then(r => { results = r; summary(); }).catch(() => {});
load();

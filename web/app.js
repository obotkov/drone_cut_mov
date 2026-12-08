"use strict";
const $ = (s) => document.querySelector(s);
const api = async (url, opt) => {
  const r = await fetch(url, opt && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(opt) });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
};
const fmt = (t) => { t = Math.max(0, t || 0); const m = Math.floor(t / 60); return `${m}:${(t - m * 60).toFixed(1).padStart(4, "0")}`; };
const enc = encodeURIComponent;

const state = { cfg: null, dir: null, clip: null, segs: [], loopSeg: null, lutTex: null, lutName: "" };

// ---------------- WebGL: видео + 3D LUT ----------------
const canvas = $("#canvas"), video = $("#video");
const gl = canvas.getContext("webgl2", { premultipliedAlpha: false });
let prog, vidTex, lutTex;
function initGL() {
  if (!gl) { showError("браузер не поддерживает WebGL2 — превью с LUT недоступно (нужен Safari 15+ или Chrome)"); return; }
  const vs = `#version 300 es
  in vec2 p; out vec2 uv; void main(){ uv = vec2((p.x+1.)/2., 1.-(p.y+1.)/2.); gl_Position = vec4(p,0,1); }`;
  const fs = `#version 300 es
  precision highp float; precision highp sampler3D;
  in vec2 uv; out vec4 o; uniform sampler2D v; uniform sampler3D lut; uniform float n; uniform int on; uniform float split;
  void main(){
    vec3 c = texture(v, uv).rgb;
    bool apply = on == 1 && uv.x >= split;
    if (apply) c = texture(lut, c * ((n - 1.) / n) + .5 / n).rgb;
    if (split > 0. && abs(uv.x - split) < .0015) c = vec3(1.);
    o = vec4(c, 1.);
  }`;
  const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(x)); return x; };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(prog);
  gl.useProgram(prog);
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  vidTex = gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, vidTex);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  gl.uniform1i(gl.getUniformLocation(prog, "v"), 0);
  gl.uniform1i(gl.getUniformLocation(prog, "lut"), 1);
}
function parseCube(text) {
  let n = 0; const vals = []; let min = [0, 0, 0], max = [1, 1, 1];
  for (const line of text.split(/\r?\n/)) {
    const l = line.trim(); if (!l || l[0] === "#") continue;
    if (l.startsWith("LUT_3D_SIZE")) n = +l.split(/\s+/)[1];
    else if (l.startsWith("DOMAIN_MIN")) min = l.split(/\s+/).slice(1).map(Number);
    else if (l.startsWith("DOMAIN_MAX")) max = l.split(/\s+/).slice(1).map(Number);
    else if (/^[-\d.]/.test(l)) { const p = l.split(/\s+/); vals.push(+p[0], +p[1], +p[2]); }
  }
  const data = new Uint8Array(n * n * n * 4);
  for (let i = 0; i < n * n * n; i++) {
    for (let c = 0; c < 3; c++) data[i * 4 + c] = Math.max(0, Math.min(255, Math.round((vals[i * 3 + c] - min[c]) / (max[c] - min[c]) * 255)));
    data[i * 4 + 3] = 255;
  }
  return { n, data };
}
async function loadLut(name) {
  state.lutName = name;
  if (!name) { state.lutTex = null; draw(); return; }
  const { n, data } = parseCube(await (await fetch(`/api/lut/${enc(name)}`)).text());
  if (!lutTex) lutTex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, lutTex);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, n, n, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, k, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.activeTexture(gl.TEXTURE0);
  state.lutTex = { n }; draw();
}
function draw() {
  if (!gl || !prog || !video.videoWidth) return;
  if (canvas.width !== video.videoWidth) { canvas.width = video.videoWidth; canvas.height = video.videoHeight; $("#stage").style.aspectRatio = `${video.videoWidth}/${video.videoHeight}`; }
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.bindTexture(gl.TEXTURE_2D, vidTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
  const on = state.lutTex && $("#lutOn").checked ? 1 : 0;
  gl.uniform1i(gl.getUniformLocation(prog, "on"), on);
  gl.uniform1f(gl.getUniformLocation(prog, "n"), state.lutTex ? state.lutTex.n : 2);
  gl.uniform1f(gl.getUniformLocation(prog, "split"), on && $("#compare").checked ? 0.5 : 0.0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}
function loop() {
  if (!video.paused || loop.dirty) { draw(); tick(); loop.dirty = false; }
  requestAnimationFrame(loop);
}

// ---------------- браузер файлов ----------------
const baseName = (p) => p.replace(/\/+$/, "").split("/").pop() || p;
function renderRootTabs(d) {
  const box = $("#rootTabs"); box.innerHTML = "";
  const roots = state.cfg.roots;
  if (roots.length < 2) return;
  for (const r of roots) {
    const b = document.createElement("button"); b.textContent = baseName(r); b.title = r;
    if (d.root === r) b.className = "active";
    b.onclick = () => browse(r); box.append(b);
  }
}
async function browse(path) {
  const d = await api(`/api/browse${path ? `?path=${enc(path)}` : ""}`);
  state.dir = d;
  renderRootTabs(d);
  const cr = $("#crumbs"); cr.innerHTML = "";
  if (d.path && d.root) {
    // хлебные крошки относительно корня: Videos / 2026 / Январь
    const rel = d.path.slice(d.root.length).split("/").filter(Boolean);
    const mk = (label, target) => { const a = document.createElement("a"); a.textContent = label; a.onclick = () => browse(target); return a; };
    cr.append(mk(baseName(d.root), d.root));
    let acc = d.root;
    for (const part of rel) { acc += "/" + part; cr.append(" / ", mk(part, acc)); }
  } else if (state.cfg.roots.length) cr.textContent = "Папки с видео";
  $("#dirs").innerHTML = ""; $("#clips").innerHTML = "";
  for (const x of d.dirs) { const li = document.createElement("li"); li.textContent = d.path ? x.name : x.path; li.title = x.path; li.onclick = () => browse(x.path); $("#dirs").append(li); }
  for (const c of d.clips) $("#clips").append(clipItem(c));
  if (!state.cfg.roots.length) {
    $("#clips").innerHTML = `<li class="empty-list" style="border:none;background:none;cursor:default">Папка с видео не выбрана.<br><br><button class="primary" id="pickFirst">Выбрать папку</button></li>`;
    $("#pickFirst").onclick = openFolders;
  } else if (d.path && !d.clips.length && !d.dirs.length) {
    $("#clips").innerHTML = `<li class="empty-list" style="border:none;background:none;cursor:default">В этой папке нет видео</li>`;
  }
  $("#analyzeFolder").disabled = !d.path || !d.clips.length;
  updateModelsButtons();
  localStorageSet("dir", d.path || "");
}
function clipItem(c) {
  const li = document.createElement("li"); li.dataset.path = c.path;
  if (state.clip && state.clip.path === c.path) li.classList.add("active");
  const s = c.summary;
  let tags = "";
  if (c.analyzing) tags += `<span class="tag">анализ…</span>`;
  else if (s) {
    tags += `<span class="tag g">${s.segments} сегм · ${Math.round(s.usable_s)}с</span>`;
    if (s.best_aesthetic != null) tags += `<span class="tag m" title="Лучшая эстетика сегмента (CLIP), из 10">★ ${s.best_aesthetic}</span>`;
    for (const [k, v] of Object.entries(s.defects_pct)) if (v >= 3 && !MODEL_KINDS.has(k)) tags += `<span class="tag ${k === "shake" ? "r" : k === "turn" ? "o" : "y"}">${DEF[k]?.label || k} ${v}%</span>`;
  } else tags += `<span class="tag">не проверен</span>`;
  if (!c.has_srt) tags += `<span class="tag">без SRT</span>`;
  li.innerHTML = `<img loading="lazy" src="/api/thumb?path=${enc(c.path)}&t=2"><div class="ci"><div class="cn">${c.name}</div><div class="cs">${tags}</div></div>`;
  li.onclick = () => openClip(c.path);
  return li;
}

// ---------------- клип ----------------
const DEF = {
  shake: { label: "тряска", color: "--shake" }, turn: { label: "поворот", color: "--turn" },
  overexposed: { label: "засвет", color: "--over" }, exposure_jump: { label: "скачок экспозиции", color: "--over" },
  underexposed: { label: "провал в тени", color: "--blur" }, blur: { label: "мыло", color: "--blur" },
  low_aesthetic: { label: "некрасиво (CLIP)", color: "--model" }, no_match: { label: "не по запросу (CLIP)", color: "--model" },
  object_excluded: { label: "лишний объект (YOLO)", color: "--model" }, object_missing: { label: "нет нужного объекта (YOLO)", color: "--model" },
};
const MODEL_KINDS = new Set(["low_aesthetic", "no_match", "object_excluded", "object_missing"]);
const segsFrom = (a) => (a ? a.segments.map((s) => ({ ...s, on: !s.reject })) : []);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

async function openClip(path) {
  const c = await api(`/api/clip?path=${enc(path)}`);
  state.clip = c; state.loopSeg = null;
  document.querySelectorAll("#clips li").forEach((li) => li.classList.toggle("active", li.dataset.path === path));
  $("#empty").hidden = true; $("#clipView").hidden = false;
  $("#clipName").textContent = c.name;
  const m = c.meta;
  const color = c.analysis?.color_md;
  $("#clipMeta").textContent = `${m.width}×${m.height} · ${m.fps.toFixed(2)} fps · ${m.codec} ${m.pix_fmt || ""} · ${fmt(m.duration)} · ${m.size > 1e9 ? (m.size / 1e9).toFixed(2) + " ГБ" : (m.size / 1e6).toFixed(0) + " МБ"}${color ? " · " + color : ""}`;
  // для лог-профиля сразу предлагаем «сочный» LUT
  if (color && /log/i.test(color) && !state.lutName && state.cfg.luts.includes("dlog_vivid.cube")) { $("#lut").value = "dlog_vivid.cube"; loadLut("dlog_vivid.cube"); }
  setSource();
  const a = c.analysis;
  $("#noAnalysis").hidden = !!a; $("#panels").hidden = !a;
  updateAnalyzeButton(); updateModelsButtons();
  const errs = Object.entries(a?.model_errors || {});
  $("#mMsg").textContent = errs.length ? "Ошибки моделей для этого клипа: " + errs.map(([k, v]) => `${k}: ${v}`).join("; ") : "";
  state.segs = segsFrom(a);
  renderSegs(); renderDefects(); renderThresholds(); drawTimeline();
}
function setSource() {
  const c = state.clip; if (!c) return;
  const useProxy = $("#source").value === "proxy" && c.proxy;
  const t = video.currentTime || 0;
  video.src = `/api/media?path=${enc(useProxy ? c.proxy : c.path)}`;
  video.addEventListener("loadeddata", () => { video.currentTime = t; draw(); }, { once: true });
}

// ---------------- таймлайн ----------------
const tl = $("#timeline");
function drawTimeline() {
  const a = state.clip?.analysis; const dur = state.clip?.meta.duration || video.duration || 1;
  const dpr = window.devicePixelRatio || 1;
  tl.width = tl.clientWidth * dpr; tl.height = tl.clientHeight * dpr;
  const ctx = tl.getContext("2d"); ctx.scale(dpr, dpr);
  const W = tl.clientWidth, H = tl.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const x = (t) => (t / dur) * W;
  // полосы: сегменты (верх), дефекты (ряды), графики
  const rows = [["segments", 0, 18], ["shake", 22, 10], ["turn", 34, 10], ["over", 46, 10], ["blur", 58, 10], ["model", 70, 10]];
  ctx.font = "10px sans-serif"; ctx.fillStyle = css("--muted");
  if (a) {
    for (const s of state.segs) {
      ctx.fillStyle = s.on ? css("--good") : css("--good-dim");
      ctx.fillRect(x(s.start), 2, Math.max(2, x(s.end) - x(s.start)), 16);
    }
    for (const d of a.defects) {
      const row = d.kind === "shake" ? rows[1] : d.kind === "turn" ? rows[2] : (d.kind === "overexposed" || d.kind === "exposure_jump") ? rows[3] : MODEL_KINDS.has(d.kind) ? rows[5] : rows[4];
      ctx.fillStyle = css(DEF[d.kind]?.color || "--muted");
      ctx.fillRect(x(d.start), row[1], Math.max(2, x(d.end) - x(d.start)), row[2]);
    }
    // графики тряски и панорамы, нормированные по порогу (линия порога = 1)
    const th = a.thresholds, top = 84, h = H - top - 4;
    const plot = (key, norm, color) => {
      const v = a[key]; if (!v) return;
      ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.beginPath();
      v.forEach((y, i) => { const yy = top + h - Math.min(2, (y || 0) / norm) / 2 * h; i ? ctx.lineTo(x(a.t[i] + th.step / 2), yy) : ctx.moveTo(0, yy); });
      ctx.stroke();
    };
    ctx.strokeStyle = "rgba(0,0,0,.18)"; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(0, top + h / 2); ctx.lineTo(W, top + h / 2); ctx.stroke(); ctx.setLineDash([]);
    plot("shake", th.shake_pct, css("--shake"));
    plot("pan", th.pan_pct_s, css("--turn"));
    plot("clip", th.clip_frac, css("--over"));
    ctx.fillStyle = css("--muted"); ctx.fillText("порог", 4, top + h / 2 - 3);
  }
  // playhead
  ctx.fillStyle = "#000"; ctx.fillRect(x(video.currentTime || 0) - 0.5, 0, 1.5, H);
}
tl.addEventListener("click", (e) => {
  const r = tl.getBoundingClientRect(); const dur = state.clip?.meta.duration || video.duration;
  video.currentTime = ((e.clientX - r.left) / r.width) * dur; state.loopSeg = null; renderSegs();
});

function tick() {
  updateThNow();
  $("#time").textContent = `${fmt(video.currentTime)} / ${fmt(video.duration)}`;
  $("#play").textContent = video.paused ? "▶" : "❚❚";
  const ls = state.loopSeg;
  if (ls && video.currentTime >= ls.end) video.currentTime = ls.start;
  drawTimeline();
}
video.addEventListener("timeupdate", tick);
video.addEventListener("seeked", () => { loop.dirty = true; });
video.addEventListener("loadeddata", () => { loop.dirty = true; });

// ---------------- сегменты ----------------
function renderSegs() {
  const tb = $("#segTable tbody"); tb.innerHTML = "";
  state.segs.forEach((s, i) => {
    const tr = document.createElement("tr"); if (state.loopSeg === s) tr.className = "playing";
    const cls = s.score >= 80 ? "hi" : s.score >= 60 ? "mid" : "lo";
    if (s.reject) tr.classList.add("rejected");
    tr.innerHTML = `<td><input type="checkbox" ${s.on ? "checked" : ""}></td><td>${i + 1}</td>
      <td><input type="number" step="0.1" value="${s.start.toFixed(1)}"></td><td><input type="number" step="0.1" value="${s.end.toFixed(1)}"></td>
      <td class="mono">${(s.end - s.start).toFixed(1)}с</td><td class="score ${cls}">${s.score ?? "—"}</td><td class="mdl">${modelCell(s)}</td>
      <td><button title="Проиграть по кругу">▶</button> <button title="Удалить">✕</button></td>`;
    const [chk, st, en] = tr.querySelectorAll("input");
    chk.onchange = () => { s.on = chk.checked; drawTimeline(); updSummary(); };
    st.onchange = () => { s.start = +st.value; renderSegs(); };
    en.onchange = () => { s.end = +en.value; renderSegs(); };
    const [pl, del] = tr.querySelectorAll("button");
    pl.onclick = () => { state.loopSeg = s; video.currentTime = s.start; video.play(); renderSegs(); };
    del.onclick = () => { state.segs.splice(i, 1); renderSegs(); };
    tb.append(tr);
  });
  updSummary(); drawTimeline();
}
function esc(t) { return String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]); }
function modelCell(s) {
  const b = [];
  if (s.aesthetic != null) b.push(`<span class="mb" title="Эстетика CLIP, из 10">★ ${s.aesthetic}</span>`);
  if (s.match != null) b.push(`<span class="mb" title="Совпадение с запросом CLIP">≈ ${s.match}%</span>`);
  if (s.objects) b.push(...Object.entries(s.objects).slice(0, 4).map(([k, v]) => `<span class="mb o" title="Объекты YOLO (макс. в кадре)">${esc(k)}${v > 1 ? " ×" + v : ""}</span>`));
  if (s.vlm) b.push(`<span class="mb v" title="${esc((s.vlm.tags || []).join(", "))}">VLM ${s.vlm.score}</span>`);
  let html = b.join(" ") || `<span class="muted">—</span>`;
  if (s.vlm?.description) html += `<div class="vlm-d">${esc(s.vlm.description)}</div>`;
  if (s.reject) html += `<div class="rej">снят: ${esc(s.reject)}</div>`;
  return html;
}
function updSummary() {
  const on = state.segs.filter((s) => s.on);
  $("#segSummary").textContent = `${on.length} из ${state.segs.length} · ${on.reduce((a, s) => a + s.end - s.start, 0).toFixed(1)} с`;
  renderOutSpec();
}

// ---------------- выходные настройки экспорта ----------------
function renderOutSpec() {
  const info = state.cfg?.codec_info?.[$("#codec").value];
  const c = state.clip, m = c?.meta;
  const on = state.segs.filter((s) => s.on);
  const rows = [];
  if (info) {
    rows.push(["Контейнер", `${info.container} (${info.ext})`]);
    rows.push(["Кодек", info.codec]);
    rows.push(["Цвет", info.bit_depth]);
    rows.push(["Качество", info.quality]);
    rows.push(["Кодирование", info.gpu && state.cfg.gpu ? `GPU (${info.gpu})` : `CPU (${info.cpu})`]);
  }
  if (m) {
    let res = `${m.width}×${m.height}`;
    if ($("#stabilize").checked) res += " (кроп при стабилизации)";
    rows.push(["Разрешение", res]);
    rows.push(["Частота", `${m.fps.toFixed(2)} к/с, как в исходнике`]);
  }
  const lut = $("#exportLut").value;
  rows.push(["Цвет. профиль", lut ? lut.replace(".cube", "") : "без изменений (как снято)"]);
  rows.push(["Звук, метаданные", "убраны (GPS, серийник)"]);
  if (state.cfg) {
    const sub = c ? c.path.split("/").slice(-2, -1)[0] : "";
    rows.push(["Папка", state.cfg.export_dir + (sub ? "/" + sub : "")]);
  }
  if (c && info) {
    const s0 = on[0] || { start: 0, end: 10 };
    const tag = [$("#stabilize").checked && "stab", lut && "lut"].filter(Boolean).join("_");
    const stem = c.name.replace(/\.[^.]+$/, "");
    rows.push(["Имя файла", `${stem}_01_${s0.start.toFixed(1).padStart(6, "0")}-${s0.end.toFixed(1).padStart(6, "0")}${tag ? "_" + tag : ""}${info.ext}`]);
  }
  const dl = $("#outSpec"); dl.innerHTML = "";
  for (const [k, v] of rows) { const dt = document.createElement("dt"); dt.textContent = k; const dd = document.createElement("dd"); dd.textContent = v; dl.append(dt, dd); }
  $("#codec").title = info?.note || "";
  const total = on.reduce((a, s) => a + s.end - s.start, 0);
  $("#expSummary").textContent = !c ? "Откройте клип, чтобы экспортировать его сегменты."
    : !c.analysis ? "Сначала проанализируйте клип или добавьте сегмент вручную."
    : on.length ? `Будет создано ${on.length} ${on.length === 1 ? "ролик" : on.length < 5 ? "ролика" : "роликов"}, всего ${total.toFixed(1)} с. ${info?.note || ""}`
    : "Не выбрано ни одного сегмента.";
  $("#exportBtn").disabled = !c || !on.length;
}
for (const id of ["#codec", "#exportLut", "#stabilize"]) $(id).addEventListener("change", renderOutSpec);
$("#segAll").onchange = (e) => { state.segs.forEach((s) => (s.on = e.target.checked)); renderSegs(); };
$("#addSeg").onclick = () => {
  const t = video.currentTime, d = state.clip.meta.duration;
  state.segs.push({ start: Math.max(0, t - 5), end: Math.min(d, t + 5), score: null, on: true });
  state.segs.sort((a, b) => a.start - b.start); renderSegs();
};
function renderDefects() {
  const ul = $("#defects"); ul.innerHTML = "";
  const a = state.clip.analysis; if (!a) return;
  if (!a.defects.length) ul.innerHTML = `<li class="muted">Брака не найдено</li>`;
  for (const d of a.defects) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="dot" style="background:var(${DEF[d.kind]?.color || "--muted"})"></span>${DEF[d.kind]?.label || d.kind} <span class="mono muted">${fmt(d.start)}–${fmt(d.end)}</span>`;
    li.onclick = () => { video.currentTime = d.start; };
    ul.append(li);
  }
}
// Пороги брака: группы, подписи, единицы, шаг и какой ряд анализа показывать как «сейчас»
const TH_GROUPS = [
  { title: "Тряска", color: "--shake", items: [
    { k: "shake_pct", label: "Дрожание кадра", unit: "% ширины", step: 0.05, series: "shake", hint: "Мелкое высокочастотное дрожание картинки (ветер, вибрации)" },
  ] },
  { title: "Резкий поворот", color: "--turn", items: [
    { k: "pan_pct_s", label: "Скорость панорамы", unit: "%/с", step: 1, series: "pan", hint: "Насколько быстро картинка уезжает вбок (рысканье)" },
    { k: "pan_accel_pct_s2", label: "Рывок", unit: "%/с²", step: 1, series: "pan_acc", hint: "Резкое начало или остановка движения камеры" },
    { k: "roll_deg_s", label: "Вращение горизонта", unit: "°/с", step: 0.5, series: "roll", hint: "Крен кадра" },
    { k: "course_deg_s", label: "Поворот по GPS", unit: "°/с", step: 1, series: "course_rate", hint: "Изменение курса дрона по телеметрии SRT" },
    { k: "gimbal_deg_s", label: "Поворот подвеса", unit: "°/с", step: 1, series: "gimbal_yaw_rate", hint: "Если модель пишет углы подвеса в SRT" },
  ] },
  { title: "Засвет и экспозиция", color: "--over", items: [
    { k: "clip_frac", label: "Доля выбитых пикселей", unit: "%", step: 0.5, pct: true, series: "clip", hint: "Пиксели ярче «уровня засвета» — пересвеченное небо, блики" },
    { k: "clip_level", label: "Уровень засвета", unit: "из 255", step: 1, hint: "С какой яркости пиксель считается выбитым" },
    { k: "luma_jump", label: "Скачок яркости", unit: "из 255 за 0.5 с", step: 1, hint: "Резкая смена яркости кадра" },
    { k: "exposure_jump_stops", label: "Скачок экспозиции", unit: "стопов", step: 0.1, series: "exposure_jump", hint: "Изменение ISO/выдержки по SRT" },
    { k: "crush_frac", label: "Провал в тенях", unit: "% кадра", step: 1, pct: true, series: "crush", hint: "Доля почти чёрных пикселей" },
  ] },
  { title: "Мыло", color: "--blur", items: [
    { k: "blur_rel", label: "Резкость ниже", unit: "× медианы клипа", step: 0.05, hint: "Кадр мыльный, если резкость меньше этой доли от обычной для клипа" },
  ] },
  { title: "Модели", color: "--model", models: true, items: [
    { k: "aesthetic_min", label: "Эстетика CLIP ниже", unit: "из 10 (0 — выкл)", step: 0.5, series: "aesthetic", hint: "Участок считается некрасивым, если оценка CLIP ниже. Типично: 4.5–5.5" },
    { k: "match_min", label: "Совпадение с запросом ниже", unit: "% (0 — выкл)", step: 5, series: "match", hint: "Только если задан текстовый запрос в «Анализ моделями»" },
    { k: "objects_require", label: "Нужен объект", text: true, placeholder: "boat, person", hint: "YOLO: в кадре должен быть хотя бы один из этих классов (COCO, через запятую)" },
    { k: "objects_exclude", label: "Без объектов", text: true, placeholder: "person, car", hint: "YOLO: участки с этими классами — брак (например, люди без релиза для стока)" },
    { k: "vlm_min", label: "Оценка VLM ниже", unit: "из 10 (0 — выкл)", step: 0.5, hint: "Сегменты с оценкой VLM ниже снимаются с отбора (остаются в списке выключенными)" },
  ] },
  { title: "Сегменты для стоков", color: "--good", items: [
    { k: "min_len", label: "Минимальная длина", unit: "с", step: 0.5 },
    { k: "max_len", label: "Максимальная длина", unit: "с", step: 1 },
    { k: "trim", label: "Отступ от брака", unit: "с", step: 0.1 },
  ] },
];
function renderThresholds() {
  const box = $("#thresholds"); box.innerHTML = "";
  const th = state.clip?.analysis?.thresholds || state.cfg.thresholds;
  const defaults = state.cfg.thresholds;
  for (const g of TH_GROUPS) {
    const sec = document.createElement("div"); sec.className = "th-group";
    sec.innerHTML = `<div class="th-title"><span class="dot" style="background:var(${g.color})"></span>${g.title}</div>`;
    for (const it of g.items) {
      const row = document.createElement("div"); row.className = "th-row"; row.title = it.hint || "";
      const val = it.text ? (th[it.k] ?? "") : it.pct ? +(th[it.k] * 100).toFixed(3) : (th[it.k] ?? 0);
      row.innerHTML = it.text
        ? `<div class="th-l"><span class="th-name"></span></div><div class="th-in"><input type="text" class="th-text" list="cocoList" spellcheck="false"></div>`
        : `<div class="th-l"><span class="th-name"></span><span class="th-now mono" data-series="${it.series || ""}" data-pct="${it.pct ? 1 : 0}"></span></div>
        <div class="th-in"><input type="number" step="${it.step}" min="0"><span class="th-u">${it.unit}</span></div>`;
      row.querySelector(".th-name").textContent = it.label;
      const inp = row.querySelector("input"); inp.value = val; inp.dataset.k = it.k; inp.dataset.pct = it.pct ? 1 : 0;
      if (it.text) { inp.dataset.text = 1; inp.placeholder = it.placeholder || ""; }
      const def = it.text ? (defaults[it.k] ?? "") : it.pct ? +(defaults[it.k] * 100).toFixed(3) : (defaults[it.k] ?? 0);
      const differs = () => (it.text ? inp.value.trim() !== def : +inp.value !== +def);
      if (differs()) inp.classList.add("changed");
      inp.addEventListener("input", () => { inp.classList.toggle("changed", differs()); $("#thMsg").textContent = "Изменено — нажмите «Применить к клипу»."; });
      sec.append(row);
    }
    box.append(sec);
  }
  updateThNow();
  $("#resegment").disabled = !state.clip?.analysis;
}
function readThresholds() {
  const out = {};
  document.querySelectorAll("#thresholds input").forEach((i) => (out[i.dataset.k] = i.dataset.text ? i.value.trim() : i.dataset.pct === "1" ? +i.value / 100 : +i.value));
  return out;
}
// значение показателя для кадра под курсором
function updateThNow() {
  const a = state.clip?.analysis;
  const i = a ? Math.min(a.t.length - 1, Math.max(0, Math.floor((video.currentTime || 0) / a.thresholds.step))) : -1;
  document.querySelectorAll("#thresholds .th-now").forEach((el) => {
    const arr = a && el.dataset.series && a[el.dataset.series];
    const v = arr ? arr[i] : null;
    if (v != null && typeof v === "object") { el.textContent = ""; return; }
    el.textContent = v == null ? "" : "сейчас " + (el.dataset.pct === "1" ? (v * 100).toFixed(1) : Math.abs(v).toFixed(v < 10 ? 2 : 1));
  });
}
$("#resegment").onclick = async () => {
  const r = await api("/api/resegment", { paths: [state.clip.path], thresholds: readThresholds() });
  state.clip.analysis = r.analysis; state.segs = segsFrom(r.analysis);
  renderSegs(); renderDefects(); renderThresholds();
  $("#thMsg").textContent = `Готово: ${r.analysis.segments.length} сегм., ${r.analysis.defects.length} участков брака.`;
  if (state.dir?.path) browse(state.dir.path);
};
$("#thSave").onclick = async () => {
  const r = await api("/api/thresholds", { thresholds: readThresholds() });
  state.cfg.thresholds = r.thresholds; renderThresholds();
  $("#thMsg").textContent = "Сохранено: эти пороги будут использоваться для новых анализов.";
};
$("#thReset").onclick = async () => {
  const r = await api("/api/thresholds", { thresholds: null });
  state.cfg.thresholds = r.thresholds;
  if (state.clip?.analysis) state.clip.analysis.thresholds = { ...state.clip.analysis.thresholds, ...r.thresholds };
  renderThresholds();
  $("#thMsg").textContent = "Заводские значения восстановлены. Нажмите «Применить к клипу», чтобы пересчитать этот клип.";
};

// ---------------- анализ нейросетями ----------------
// Настройки моделей хранятся на сервере (settings.json) и применяются ко всем новым анализам.
const COCO = "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush".split(",");
(() => { const dl = document.createElement("datalist"); dl.id = "cocoList"; for (const c of COCO) dl.append(new Option(c)); document.body.append(dl); })();

function readModels() {
  const m = { ...state.cfg.models };
  document.querySelectorAll("#modelsPane [data-m]").forEach((el) => {
    const k = el.dataset.m;
    m[k] = el.type === "checkbox" ? el.checked : el.type === "number" ? +el.value : el.value.trim();
  });
  if (!m.vlm_prompt) m.vlm_prompt = state.cfg.default_vlm_prompt;
  return m;
}
function renderModels(st) {
  const m = st?.settings || state.cfg.models;
  document.querySelectorAll("#modelsPane [data-m]").forEach((el) => {
    const v = m[el.dataset.m];
    if (el.type === "checkbox") el.checked = !!v; else el.value = v ?? "";
  });
  if (!st) return;
  const dev = st.torch.installed ? (st.torch.cuda ? `GPU: ${st.torch.device}` : "PyTorch без CUDA — CPU, медленно") : "";
  const line = (ok, okText, badText) => `<span class="ms ${ok ? "ok" : "bad"}">${ok ? okText : badText}</span>`;
  $("#mClipSt").innerHTML = line(st.clip.available, dev || "готово", `нет пакетов: ${st.clip.missing.join(", ")}`);
  $("#mYoloSt").innerHTML = line(st.yolo.available, dev || "готово", "нет пакета: ultralytics");
  const vm = st.vlm.models.filter((x) => /vl|llava|gemma3|minicpm-v|moondream|vision|pixtral|mistral-small3/i.test(x));
  $("#mVlmSt").innerHTML = !st.vlm.available ? line(false, "", `Ollama не отвечает: ${esc(m.ollama_url)}`)
    : st.vlm.has_model ? line(true, `Ollama: ${esc(m.vlm_model)} есть`, "")
    : line(false, "", `в Ollama нет ${esc(m.vlm_model)} — ollama pull ${esc(m.vlm_model)}`);
  const dl = $("#vlmList"); dl.innerHTML = ""; for (const x of (vm.length ? vm : st.vlm.models)) dl.append(new Option(x));
  for (const [id, ok] of [["#mClip", st.clip.available], ["#mYolo", st.yolo.available], ["#mVlm", st.vlm.available]]) $(id).closest(".m-block").classList.toggle("off", !ok);
  updateModelsButtons();
}
function updateModelsButtons() {
  const any = ["#mClip", "#mYolo", "#mVlm"].some((id) => $(id).checked);
  $("#mRun").disabled = !any || !state.clip;
  $("#mRunFolder").disabled = !any || !state.dir?.path;
}
async function refreshModelsStatus() {
  try { renderModels(await api("/api/models/status")); } catch (e) { $("#mMsg").textContent = "Статус моделей: " + e.message; }
}
document.querySelectorAll("#modelsPane [data-m]").forEach((el) => el.addEventListener("input", () => { $("#mMsg").textContent = "Изменено — нажмите «Сохранить», чтобы применять к новым анализам."; updateModelsButtons(); }));
$("#mSave").onclick = async () => {
  const r = await api("/api/models", { settings: readModels() });
  state.cfg.models = r.settings; renderModels(r);
  $("#mMsg").textContent = r.settings.clip_enabled || r.settings.yolo_enabled || r.settings.vlm_enabled
    ? "Сохранено: включённые модели будут работать при каждом анализе." : "Сохранено: модели выключены, анализ только по порогам.";
};
async function runModels(body) {
  const r = await api("/api/models/run", { ...body, settings: readModels() });
  $("#mMsg").textContent = r.jobs.length ? `Запущено: ${r.stages.join(", ")} (${r.jobs.length} клип.). Прогресс — в «Очереди».` : "Клип уже в очереди.";
  if (state.clip && body.paths?.includes(state.clip.path)) { state.analyzing.add(state.clip.path); updateAnalyzeButton(); }
  pollJobs();
}
$("#mRun").onclick = () => runModels({ paths: [state.clip.path] }).catch((e) => ($("#mMsg").textContent = e.message));
$("#mRunFolder").onclick = () => runModels({ folder: state.dir.path }).catch((e) => ($("#mMsg").textContent = e.message));
$("#mRefresh").onclick = refreshModelsStatus;

// ---------------- анализ / экспорт / задачи ----------------
// Кнопка «Анализировать» зависит от того, идёт ли анализ именно открытого клипа
state.analyzing = new Set(); state.analyzeErrors = {};
function updateAnalyzeButton() {
  const b = $("#analyzeOne"); if (!state.clip) return;
  const busy = state.analyzing.has(state.clip.path);
  const err = state.analyzeErrors[state.clip.path];
  b.disabled = busy;
  b.textContent = busy ? "Анализ идёт…" : err ? "Повторить анализ" : "Анализировать";
  $("#noAnalysisText").textContent = err ? `Анализ не удался: ${err}` : busy ? "Клип анализируется, это займёт немного времени." : "Клип ещё не проанализирован.";
}
$("#analyzeOne").onclick = async () => {
  const path = state.clip.path;
  state.analyzing.add(path); delete state.analyzeErrors[path]; updateAnalyzeButton();
  try { await api("/api/analyze", { paths: [path], force: true }); }
  catch (e) { state.analyzing.delete(path); state.analyzeErrors[path] = e.message; updateAnalyzeButton(); return; }
  pollJobs();
};
$("#analyzeFolder").onclick = async () => { const r = await api("/api/analyze", { folder: state.dir.path }); if (!r.jobs.length) alert("Все клипы уже проанализированы"); pollJobs(); browse(state.dir.path); };
$("#exportBtn").onclick = async () => {
  const segs = state.segs.filter((s) => s.on).map(({ start, end }) => ({ start, end }));
  if (!segs.length) return alert("Не выбрано ни одного сегмента");
  const r = await api("/api/export", { path: state.clip.path, segments: segs, codec: $("#codec").value, lut: $("#exportLut").value || null, stabilize: $("#stabilize").checked });
  pollJobs(); console.log("export to", r.out_dir);
};
let lastActive = 0;
async function pollJobs() {
  const jobs = await api("/api/jobs");
  const ul = $("#jobs ul"); ul.innerHTML = "";
  const active = jobs.filter((j) => j.status === "queued" || j.status === "running").length;
  const nowAnalyzing = new Set(jobs.filter((j) => j.kind === "analyze" && (j.status === "queued" || j.status === "running")).map((j) => j.title));
  // ошибки анализа: берём самую свежую задачу по каждому клипу (список отсортирован от новых к старым)
  const seen = new Set();
  for (const j of jobs) {
    if (j.kind !== "analyze" || seen.has(j.title)) continue;
    seen.add(j.title);
    if (j.status === "error") state.analyzeErrors[j.title] = j.error; else delete state.analyzeErrors[j.title];
  }
  const finished = [...state.analyzing].filter((p) => !nowAnalyzing.has(p));
  state.analyzing = nowAnalyzing;
  $("#jobCount").textContent = active ? `в работе ${active}` : "";
  if (!jobs.length) ul.innerHTML = `<li class="muted small empty-q">Пока пусто. Здесь появятся анализ и экспорт.</li>`;
  for (const j of jobs.slice(0, 30)) {
    const li = document.createElement("li");
    const name = j.kind === "analyze" ? "анализ " + j.title.split("/").pop() : "экспорт " + j.title;
    const st = { queued: "в очереди", running: "идёт…", done: "готово", error: "ошибка" }[j.status];
    li.innerHTML = `<span class="st ${j.status}">${st}</span>${name}` +
      (j.status === "running" && j.log.length ? `<div class="file">${esc(j.log[j.log.length - 1])}</div>` : "") +
      (j.error ? `<div class="err">${j.error.slice(0, 300)}</div>` : "") +
      (j.result?.file ? `<div class="file" title="${j.result.file}">${j.result.file.split("/").pop()} · ${(j.result.size / 1e6).toFixed(1)} МБ</div>` : "");
    ul.append(li);
  }
  // анализ закончился — обновим список и открытый клип
  if ((lastActive && active < lastActive) || finished.length) {
    if (state.dir?.path) browse(state.dir.path);
    if (state.clip && finished.includes(state.clip.path)) openClip(state.clip.path);
    else if (state.clip && !state.clip.analysis) {
      const c = await api(`/api/clip?path=${enc(state.clip.path)}`);
      if (c.analysis) openClip(state.clip.path);
    }
  }
  updateAnalyzeButton();
  lastActive = active;
  if (active) setTimeout(pollJobs, 1500);
}

// ---------------- управление ----------------
$("#play").onclick = () => (video.paused ? video.play() : video.pause());
$("#source").onchange = setSource;
$("#lut").onchange = (e) => { loadLut(e.target.value); localStorageSet("lut", e.target.value); };
$("#lutOn").onchange = draw; $("#compare").onchange = () => { $("#compareLabel").hidden = !$("#compare").checked; draw(); };
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.code === "Space") { e.preventDefault(); $("#play").click(); }
  else if (e.key === "l" || e.key === "д") { $("#lutOn").click(); }
  else if (e.key === "c" || e.key === "с") { $("#compare").click(); }
  else if (e.key === "ArrowRight") video.currentTime += e.shiftKey ? 5 : 1 / 30 * 5;
  else if (e.key === "ArrowLeft") video.currentTime -= e.shiftKey ? 5 : 1 / 30 * 5;
});
window.addEventListener("resize", drawTimeline);
function localStorageSet(k, v) { try { localStorage.setItem("dr_" + k, v); } catch {} }
function localStorageGet(k) { try { return localStorage.getItem("dr_" + k); } catch { return null; } }

// ---------------- выбор папок ----------------
const dlg = $("#foldersDlg");
function renderFolderLists() {
  const ul = $("#rootList"); ul.innerHTML = "";
  if (!state.cfg.roots.length) ul.innerHTML = `<li class="muted small empty">Пока ни одной — добавьте ниже</li>`;
  for (const r of state.cfg.roots) {
    const li = document.createElement("li");
    li.innerHTML = `<code></code><button type="button" title="Убрать из списка (файлы не удаляются)">Убрать</button>`;
    li.querySelector("code").textContent = r;
    li.querySelector("button").onclick = () => saveFolders({ roots: state.cfg.roots.filter((x) => x !== r) });
    ul.append(li);
  }
  $("#exportDirVal").textContent = state.cfg.export_dir;
  $("#uploadDirVal").textContent = state.cfg.upload_dir;
}
async function saveFolders(body) {
  try {
    const r = await api("/api/folders", body);
    state.cfg.roots = r.roots; state.cfg.export_dir = r.export_dir;
    renderFolderLists();
    srcPicker.refresh(); outPicker.refresh();
    await browse(body.roots && r.roots.length ? r.roots[r.roots.length - 1] : (state.dir?.path && r.roots.length ? state.dir.path : null)).catch(() => browse(null));
  } catch (e) { alert(e.message); }
}
// Мини-проводник по папкам сервера; используется дважды: для исходников и для экспорта.
function makePicker(root, { canPick, onPick }) {
  const q = (sel) => root.querySelector(sel);
  const pk = { cur: null };
  pk.open = async (path) => {
    try {
      const d = await api(`/api/fs${path ? `?path=${enc(path)}` : ""}`);
      pk.cur = d.path; q("input").value = d.path;
      const sc = q(".shortcuts"); sc.innerHTML = "";
      for (const x of d.shortcuts) { const b = document.createElement("button"); b.type = "button"; b.textContent = x.name; b.onclick = () => pk.open(x.path); sc.append(b); }
      const ul = q(".fsDirs"); ul.innerHTML = "";
      if (d.parent) { const li = document.createElement("li"); li.className = "up"; li.textContent = "↑ на уровень выше"; li.onclick = () => pk.open(d.parent); ul.append(li); }
      for (const x of d.dirs) {
        const li = document.createElement("li");
        li.innerHTML = `<span>📁</span><span class="nm"></span><span class="n">${x.videos ? x.videos + " видео" : ""}</span>`;
        li.querySelector(".nm").textContent = x.name;
        li.onclick = () => pk.open(x.path); ul.append(li);
      }
      if (!d.dirs.length && !d.parent) ul.innerHTML = `<li class="muted">Пусто</li>`;
      q(".fsInfo").textContent = d.videos ? `Здесь ${d.videos} видео` : "Здесь видео нет";
      pk.refresh();
    } catch (e) { q(".fsInfo").textContent = e.message; }
  };
  pk.refresh = () => { q(".pick").disabled = !pk.cur || !canPick(pk.cur); };
  q(".go").onclick = () => pk.open(q("input").value.trim());
  q("input").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); pk.open(q("input").value.trim()); } });
  q(".pick").onclick = async () => { await onPick(pk.cur); pk.refresh(); };
  return pk;
}
const srcPicker = makePicker($("#srcPicker"), {
  canPick: (p) => !state.cfg.roots.includes(p),
  onPick: (p) => saveFolders({ roots: [...state.cfg.roots, p] }),
});
const outPicker = makePicker($("#outPicker"), {
  canPick: (p) => p !== state.cfg.export_dir,
  onPick: (p) => saveFolders({ export_dir: p }),
});
function openFolders() {
  renderFolderLists();
  srcPicker.open(state.dir?.path || state.cfg.roots[0] || null);
  outPicker.open(state.cfg.export_dir);
  dlg.showModal();
}
$("#foldersBtn").onclick = openFolders;

// ---------------- загрузка с этого устройства ----------------
const UP_EXT = /\.(mp4|mov|lrf|srt)$/i;
const upRank = (n) => (/\.srt$/i.test(n) ? 0 : /\.lrf$/i.test(n) ? 1 : 2);   // сначала лёгкие файлы
const fmtSize = (b) => (b > 1e9 ? (b / 1e9).toFixed(2) + " ГБ" : (b / 1e6).toFixed(1) + " МБ");
let upXhr = null, upCancelled = false;

async function entriesToFiles(items) {
  // перетаскивание папки: обходим её рекурсивно
  const out = [];
  const walk = async (entry, prefix) => {
    if (entry.isFile) {
      const f = await new Promise((res, rej) => entry.file(res, rej));
      out.push({ file: f, rel: prefix + f.name });
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      let batch;
      do {
        batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        for (const e of batch) await walk(e, prefix + entry.name + "/");
      } while (batch.length);
    }
  };
  for (const it of items) { const e = it.webkitGetAsEntry && it.webkitGetAsEntry(); if (e) await walk(e, ""); }
  return out;
}

function putChunk(url, blob, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest(); upXhr = x;
    x.open("PUT", url);
    x.upload.onprogress = (e) => onProgress(e.loaded);
    x.onload = () => (x.status < 300 ? resolve(JSON.parse(x.responseText)) : reject(new Error(x.responseText || x.status)));
    x.onerror = () => reject(new Error("сеть недоступна"));
    x.onabort = () => reject(new Error("отменено"));
    x.send(blob);
  });
}

async function uploadFiles(list) {
  // list: [{file, rel}] ; rel = "Папка/DJI_..MP4" при выборе папки
  list = list.filter(({ file }) => UP_EXT.test(file.name) && !file.name.startsWith("."));
  if (!list.length) return alert("Не нашлось файлов MP4, MOV, LRF или SRT");
  const top = list.find((x) => x.rel.includes("/"))?.rel.split("/")[0];
  const folder = top || "upload-" + new Date().toISOString().slice(0, 10);
  list.sort((a, b) => upRank(a.file.name) - upRank(b.file.name) || a.file.name.localeCompare(b.file.name));
  if (dlg.open) dlg.close();
  const box = $("#upload"); box.hidden = false; upCancelled = false;
  $("#upTitle").textContent = `Загрузка «${folder}»`;
  let plan;
  try { plan = await api("/api/upload/plan", { folder, files: list.map(({ file }) => ({ name: file.name, size: file.size })) }); }
  catch (e) { $("#upInfo").textContent = "Ошибка: " + e.message; return; }
  const offs = Object.fromEntries(plan.files.map((f) => [f.name, f]));
  const total = list.reduce((a, { file }) => a + file.size, 0);
  let done = list.reduce((a, { file }) => a + (offs[file.name]?.status === "done" ? file.size : 0), 0);
  const t0 = performance.now(), base = done;
  let lastRefresh = 0;
  const show = (extra) => {
    $("#upBar").style.width = (total ? (done / total) * 100 : 100).toFixed(1) + "%";
    const sp = (done - base) / Math.max(0.5, (performance.now() - t0) / 1000);
    const left = sp > 0 ? Math.round((total - done) / sp) : 0;
    $("#upInfo").textContent = `${fmtSize(done)} из ${fmtSize(total)}` + (sp > 0 && done < total ? ` · ${fmtSize(sp)}/с · осталось ~${left > 90 ? Math.round(left / 60) + " мин" : left + " с"}` : "") + (extra ? "\n" + extra : "");
  };
  show();
  for (const { file } of list) {
    if (upCancelled) break;
    const st = offs[file.name];
    if (st?.status === "done") continue;
    let off = st?.offset || 0;
    const startDone = done - 0;
    done += off;
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const url = `/api/upload?folder=${enc(folder)}&name=${enc(file.name)}&total=${file.size}&offset=${off}`;
        const before = done;
        const r = await putChunk(url, file.slice(off), (loaded) => { done = before + loaded; show(file.name); });
        done = startDone + file.size;
        if (r.done && /\.(mp4|mov)$/i.test(file.name) && performance.now() - lastRefresh > 3000) {
          lastRefresh = performance.now();
          refreshAfterUpload(r.dir);
        }
        break;
      } catch (e) {
        if (upCancelled) break;
        if (attempt === 2) { $("#upInfo").textContent = `Ошибка на ${file.name}: ${e.message}. Повторите — загрузка продолжится с места остановки.`; return; }
        // докачка: узнаём, сколько уже на сервере
        const p = await api("/api/upload/plan", { folder, files: [{ name: file.name, size: file.size }] }).catch(() => null);
        off = p?.files[0]?.offset || 0; done = startDone + off;
      }
    }
  }
  if (upCancelled) { $("#upInfo").textContent = "Отменено. Уже загруженное сохранено, повторная загрузка продолжит с места остановки."; return; }
  show("Готово. Запускаю анализ…");
  state.cfg = await api("/api/config");
  await browse(plan.dir).catch(() => {});
  await api("/api/analyze", { folder: plan.dir }).catch(() => {});
  pollJobs();
  setTimeout(() => { if (!upXhr || upXhr.readyState === 4) $("#upload").hidden = true; }, 6000);
}
async function refreshAfterUpload(dir) {
  state.cfg = await api("/api/config");
  if (!state.dir?.path || state.dir.path === dir) browse(dir).catch(() => {});
}
$("#upCancel").onclick = () => { upCancelled = true; if (upXhr) upXhr.abort(); $("#upload").hidden = true; };
$("#pickDir").onclick = () => $("#dirInput").click();
$("#pickFiles").onclick = () => $("#filesInput").click();
$("#dirInput").onchange = (e) => { uploadFiles([...e.target.files].map((f) => ({ file: f, rel: f.webkitRelativePath || f.name }))); e.target.value = ""; };
$("#filesInput").onchange = (e) => { uploadFiles([...e.target.files].map((f) => ({ file: f, rel: f.name }))); e.target.value = ""; };
let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
window.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth++; document.body.classList.add("dragging"); });
window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dragging"); } });
window.addEventListener("drop", async (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault(); dragDepth = 0; document.body.classList.remove("dragging");
  const items = [...e.dataTransfer.items];
  const list = items.length && items[0].webkitGetAsEntry ? await entriesToFiles(items) : [...e.dataTransfer.files].map((f) => ({ file: f, rel: f.name }));
  uploadFiles(list);
});

function showLan() {
  const urls = state.cfg.lan_urls || [];
  const b = $("#lanLink");
  if (!urls.length) { b.hidden = true; return; }
  b.hidden = false; b.textContent = urls[0].replace(/^http:\/\//, "");
  b.title = "Открыть с другого компьютера в этой сети:\n" + urls.join("\n") + "\n\nНажмите, чтобы скопировать ссылку";
  b.onclick = async () => {
    try { await navigator.clipboard.writeText(urls[0]); b.textContent = "ссылка скопирована"; }
    catch { prompt("Ссылка для другого компьютера:", urls[0]); }
    setTimeout(() => (b.textContent = urls[0].replace(/^http:\/\//, "")), 1500);
  };
}

// Ошибки показываем на странице: на Mac/iPad консоль браузера под рукой не всегда.
function showError(msg) {
  let el = $("#errBanner");
  if (!el) { el = document.createElement("div"); el.id = "errBanner"; el.onclick = () => el.remove(); document.body.append(el); }
  el.textContent = "Ошибка: " + msg + " (нажмите, чтобы скрыть)";
}
window.addEventListener("error", (e) => showError(e.message || String(e.error)));
window.addEventListener("unhandledrejection", (e) => showError(e.reason?.message || String(e.reason)));
const under = (p, root) => p === root || p.startsWith(root.replace(/\/+$/, "") + "/");

(async function init() {
  try { initGL(); } catch (e) { showError("WebGL: " + e.message); }
  state.cfg = await api("/api/config");
  try {
    $("#gpu").textContent = state.cfg.gpu ? "GPU: NVENC" : "GPU нет — CPU";
    $("#gpu").classList.toggle("on", state.cfg.gpu);
    showLan();
    for (const l of state.cfg.luts) { $("#lut").add(new Option(l.replace(".cube", ""), l)); $("#exportLut").add(new Option(l.replace(".cube", ""), l)); }
    const labels = { h264: "H.264 MP4 (NVENC)", hevc10: "HEVC 10-bit MOV (NVENC)", prores: "ProRes 422 HQ (CPU)" };
    for (const c of state.cfg.codecs) $("#codec").add(new Option(labels[c] || c, c));
    const savedLut = localStorageGet("lut");
    if (gl && savedLut && state.cfg.luts.includes(savedLut)) { $("#lut").value = savedLut; loadLut(savedLut).catch((e) => showError("LUT: " + e.message)); }
    loop();
    renderOutSpec();
    renderModels(null); refreshModelsStatus();
  } catch (e) { showError(e.message); }
  // сохранённая папка могла быть убрана из исходников — тогда открываем первый корень
  const saved = localStorageGet("dir");
  const start = saved && state.cfg.roots.some((r) => under(saved, r)) ? saved : state.cfg.roots[0] || null;
  try { await browse(start); } catch { await browse(null); }
  pollJobs();
})();

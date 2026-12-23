// Spectrum Awareness Dashboard — front end.
// Receives: JSON {type:"status"|"meta"} and binary frames [uint32 sweep#][float32 dB x n].
"use strict";

const $ = (id) => document.getElementById(id);

const S = {
  meta: null,
  live: null, avg: null, max: null,
  status: null,
  dbMin: -90, dbMax: -20,
  show: { live: true, avg: true, max: true, bands: true, sigs: true },
  paused: false,
  guide: { categories: {}, bands: [] },
  signals: null,        // latest identification snapshot from the server
  view: [],             // the same signals, steadied for display (see airlist.js)
  onlyCats: new Set(),  // category chips switched on; empty = show everything
  openGroups: new Set(), // folded rows the user has opened
  fmStations: new Set(),
  selId: null,          // signal selected in the "On the air" list
  hoverId: null,        // signal hovered in the list
  showRecent: true,
  sel: null,            // {x0, x1} in CSS px while dragging, or committed {f0, f1}
  hoverX: null,
  dirty: true,
  editing: false,       // user is editing sweep controls; don't overwrite from status
};

// ------------------------------------------------------------------ colormap (turbo)
const LUT = new Uint8ClampedArray(256 * 3);
for (let i = 0; i < 256; i++) {
  const t = i / 255;
  const r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  const dark = Math.min(1, t * 4); // pull the noise floor toward black
  LUT[i * 3] = 255 * r * dark; LUT[i * 3 + 1] = 255 * g * dark; LUT[i * 3 + 2] = 255 * b * dark;
}

// ------------------------------------------------------------------ canvases
const spec = $("spec"), wf = $("wf"), cbar = $("cbar");
const sctx = spec.getContext("2d");
const wctx = wf.getContext("2d", { willReadFrequently: false });
const rowCanvas = document.createElement("canvas");
const rctx = rowCanvas.getContext("2d");
let dpr = window.devicePixelRatio || 1;
let colMap = null; // per device-pixel column: [binStart, binEnd)

function resize() {
  dpr = window.devicePixelRatio || 1;
  for (const c of [spec, wf, cbar]) {
    const r = c.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (c.width !== w || c.height !== h) {
      if (c === wf && c.width > 1) {
        // keep waterfall history across resizes
        const tmp = document.createElement("canvas");
        tmp.width = c.width; tmp.height = c.height;
        tmp.getContext("2d").drawImage(c, 0, 0);
        c.width = w; c.height = h;
        wctx.imageSmoothingEnabled = false;
        wctx.drawImage(tmp, 0, 0, tmp.width, tmp.height, 0, 0, w, tmp.height * (w / tmp.width));
      } else { c.width = w; c.height = h; }
    }
  }
  buildColMap();
  drawColorbar();
  S.dirty = true;
}
window.addEventListener("resize", resize);

const PAD = { l: 48, r: 24, t: 22, b: 22 }; // spectrum plot padding, CSS px

function plotRect() {
  return { x: PAD.l * dpr, y: PAD.t * dpr, w: spec.width - (PAD.l + PAD.r) * dpr, h: spec.height - (PAD.t + PAD.b) * dpr };
}

function buildColMap() {
  if (!S.meta) { colMap = null; return; }
  const n = S.meta.n, W = wf.width;
  colMap = new Int32Array(W * 2);
  for (let x = 0; x < W; x++) {
    const a = Math.floor((x * n) / W);
    const b = Math.max(a + 1, Math.floor(((x + 1) * n) / W));
    colMap[2 * x] = a; colMap[2 * x + 1] = Math.min(b, n);
  }
}

// helpers: frequency <-> pixel within the spectrum plot
const fStart = () => S.meta.start_hz;
const fSpan = () => S.meta.bin_hz * S.meta.n;
function xToF(xCss) { const p = plotRect(); return fStart() + ((xCss * dpr - p.x) / p.w) * fSpan(); }
function fToX(f) { const p = plotRect(); return p.x + ((f - fStart()) / fSpan()) * p.w; }
function dbToY(db) { const p = plotRect(); return p.y + p.h * (1 - (db - S.dbMin) / (S.dbMax - S.dbMin)); }

function fmtF(hz) {
  if (hz >= 1e9) return (hz / 1e9).toFixed(hz % 1e9 === 0 ? 0 : 3).replace(/\.?0+$/, "") + " GHz";
  if (hz >= 1e6) return (hz / 1e6).toFixed(3).replace(/\.?0+$/, "") + " MHz";
  return (hz / 1e3).toFixed(1).replace(/\.0$/, "") + " kHz";
}
function niceStep(range, target) {
  const raw = range / target, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * mag >= raw) return m * mag;
  return 10 * mag;
}

// ------------------------------------------------------------------ data handling
const air = new AirList();
function onMeta(m) {
  S.meta = m;
  S.live = new Float32Array(m.n).fill(NaN);
  S.avg = null; S.max = null; S.sel = null; S.selId = null; S.signals = null; S.view = []; air.clear();
  $("sweep-sel").hidden = true;
  wctx.fillStyle = "#000"; wctx.fillRect(0, 0, wf.width, wf.height);
  buildColMap();
  $("p-bins").textContent = m.raw_bins.toLocaleString() + (m.raw_bins !== m.n ? ` → ${m.n}` : "");
  $("p-rbw").textContent = fmtF(m.raw_bin_hz);
  S.dirty = true;
}

function onFrame(buf) {
  if (!S.meta) return;
  const data = new Float32Array(buf, 4);
  if (data.length !== S.meta.n) return; // frame from a grid we haven't got meta for yet
  S.live = data;
  if (!S.avg) { S.avg = Float32Array.from(data); S.max = Float32Array.from(data); }
  else {
    const a = 0.15;
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (Number.isNaN(v)) continue;
      S.avg[i] = Number.isNaN(S.avg[i]) ? v : S.avg[i] + a * (v - S.avg[i]);
      if (!(S.max[i] >= v)) S.max[i] = v;
    }
  }
  if (!S.paused) pushWaterfallRow(data);
  S.dirty = true;
}

function pushWaterfallRow(data) {
  if (!colMap) return;
  // Row height adapts to frame rate so the waterfall scrolls at a readable ~12 rows/s
  // whether we're sweeping 6 GHz at 1 sweep/s or 20 MHz at 30.
  const fps = Math.min(20, (S.status && S.status.sweep_rate) || 10);
  const W = wf.width, H = wf.height;
  const rh = Math.round(Math.max(1, Math.min(12, 12 / Math.max(fps, 0.5))) * dpr);
  wctx.drawImage(wf, 0, 0, W, H - rh, 0, rh, W, H - rh);
  if (rowCanvas.width !== W) { rowCanvas.width = W; rowCanvas.height = 1; }
  const img = rctx.createImageData(W, 1), px = img.data;
  const lo = S.dbMin, k = 255 / (S.dbMax - S.dbMin);
  for (let x = 0; x < W; x++) {
    let m = -Infinity;
    for (let i = colMap[2 * x]; i < colMap[2 * x + 1]; i++) if (data[i] > m) m = data[i];
    const o = x * 4;
    if (m === -Infinity) { px[o] = px[o + 1] = px[o + 2] = 0; px[o + 3] = 255; continue; }
    const c = Math.max(0, Math.min(255, Math.round((m - lo) * k))) * 3;
    px[o] = LUT[c]; px[o + 1] = LUT[c + 1]; px[o + 2] = LUT[c + 2]; px[o + 3] = 255;
  }
  rctx.putImageData(img, 0, 0);
  wctx.imageSmoothingEnabled = false;
  wctx.drawImage(rowCanvas, 0, 0, W, 1, 0, 0, W, rh);
}

// ------------------------------------------------------------------ spectrum render
function trace(arr, color, width) {
  const p = plotRect(), n = arr.length, cols = Math.max(1, Math.floor(p.w));
  sctx.strokeStyle = color; sctx.lineWidth = width * dpr; sctx.beginPath();
  let pen = false;
  for (let c = 0; c < cols; c++) {
    const a = Math.floor((c * n) / cols), b = Math.max(a + 1, Math.floor(((c + 1) * n) / cols));
    let m = -Infinity;
    for (let i = a; i < b && i < n; i++) if (arr[i] > m) m = arr[i];
    if (m === -Infinity) { pen = false; continue; }
    const x = p.x + c + 0.5, y = Math.max(p.y, Math.min(p.y + p.h, dbToY(m)));
    if (pen) sctx.lineTo(x, y); else { sctx.moveTo(x, y); pen = true; }
  }
  sctx.stroke();
}

function render() {
  requestAnimationFrame(render);
  if (!S.dirty) return;
  S.dirty = false;
  const W = spec.width, H = spec.height, p = plotRect();
  sctx.fillStyle = "#07090b"; sctx.fillRect(0, 0, W, H);
  sctx.font = `${10 * dpr}px ui-monospace, Consolas, monospace`;
  sctx.textBaseline = "middle";

  // dB grid
  const dStep = niceStep(S.dbMax - S.dbMin, 7);
  sctx.strokeStyle = "#141c21"; sctx.lineWidth = 1; sctx.fillStyle = "#6c7a83"; sctx.textAlign = "right";
  for (let d = Math.ceil(S.dbMin / dStep) * dStep; d <= S.dbMax; d += dStep) {
    const y = Math.round(dbToY(d)) + 0.5;
    sctx.beginPath(); sctx.moveTo(p.x, y); sctx.lineTo(p.x + p.w, y); sctx.stroke();
    sctx.fillText(String(d), p.x - 6 * dpr, y);
  }
  if (!S.meta) {
    sctx.textAlign = "center"; sctx.fillStyle = "#6c7a83";
    sctx.fillText("waiting for first sweep…", W / 2, H / 2);
    return;
  }

  // frequency grid
  const fStep = niceStep(fSpan(), Math.max(3, Math.floor(p.w / (110 * dpr))));
  sctx.textAlign = "center";
  for (let f = Math.ceil(fStart() / fStep) * fStep; f <= fStart() + fSpan(); f += fStep) {
    const x = Math.round(fToX(f)) + 0.5;
    sctx.strokeStyle = "#141c21";
    sctx.beginPath(); sctx.moveTo(x, p.y); sctx.lineTo(x, p.y + p.h); sctx.stroke();
    const label = fmtF(f), lw = sctx.measureText(label).width / 2;
    if (x - lw >= 0 && x + lw <= W) { sctx.fillStyle = "#6c7a83"; sctx.fillText(label, x, p.y + p.h + 11 * dpr); }
  }

  // band overlay
  if (S.show.bands) drawBands(p);

  if (S.show.sigs) drawSignals(p);

  // traces
  if (S.show.max && S.max) trace(S.max, "rgba(255,179,71,0.85)", 1);
  if (S.show.avg && S.avg) trace(S.avg, "rgba(143,163,255,0.9)", 1);
  if (S.show.live && S.live) trace(S.live, "#3fd0c9", 1.2);

  // selection
  const sel = S.sel;
  if (sel) {
    const x0 = sel.f0 !== undefined ? fToX(sel.f0) : sel.x0 * dpr;
    const x1 = sel.f1 !== undefined ? fToX(sel.f1) : sel.x1 * dpr;
    sctx.fillStyle = "rgba(63,208,201,0.10)"; sctx.strokeStyle = "rgba(63,208,201,0.6)";
    sctx.fillRect(Math.min(x0, x1), p.y, Math.abs(x1 - x0), p.h);
    sctx.strokeRect(Math.min(x0, x1) + 0.5, p.y + 0.5, Math.abs(x1 - x0), p.h);
  }

  // crosshair
  if (S.hoverX !== null) {
    const x = Math.round(S.hoverX * dpr) + 0.5;
    if (x >= p.x && x <= p.x + p.w) {
      sctx.strokeStyle = "rgba(200,210,216,0.35)";
      sctx.beginPath(); sctx.moveTo(x, p.y); sctx.lineTo(x, p.y + p.h); sctx.stroke();
    }
  }
  sctx.strokeStyle = "#243038"; sctx.strokeRect(p.x + 0.5, p.y + 0.5, p.w - 1, p.h - 1);
}

function catColor(cat, a) {
  const c = (S.guide.categories[cat] || {}).color || "#8a9aa5";
  if (a === undefined) return c;
  const n = parseInt(c.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

function drawBands(p) {
  const f0 = fStart(), f1 = f0 + fSpan();
  sctx.textAlign = "left";
  let lastLabelEnd = -Infinity;
  for (const b of S.guide.bands) {
    const lo = b.lo * 1e6, hi = b.hi * 1e6;
    if (hi < f0 || lo > f1) continue;
    const xa = Math.max(p.x, fToX(lo)), xb = Math.min(p.x + p.w, fToX(hi));
    sctx.fillStyle = catColor(b.category, 0.05);
    sctx.fillRect(xa, p.y, Math.max(1, xb - xa), p.h);
    sctx.fillStyle = catColor(b.category, 0.55);
    sctx.fillRect(xa, p.y - 6 * dpr, Math.max(1, xb - xa), 2 * dpr);
    const w = sctx.measureText(b.name).width;
    if (xa > lastLabelEnd + 6 * dpr && xa + w < p.x + p.w) {
      sctx.fillStyle = catColor(b.category, 0.8); sctx.fillText(b.name, xa, p.y - 13 * dpr);
      lastLabelEnd = xa + w;
    }
  }
}

// Identified signals: colored span along the bottom of the plot, a tag above the
// strongest ones, and a highlight for the one selected in the list.
function drawSignals(p) {
  if (!S.signals) return;
  const f0 = fStart(), f1 = f0 + fSpan();
  const items = visible().filter((it) => it.state !== "recent" && it.f_hi >= f0 && it.f_lo <= f1);
  const focus = S.hoverId ?? S.selId;
  for (const it of visible()) {
    if (it.id !== focus || it.f_hi < f0 || it.f_lo > f1) continue;
    const xa = Math.max(p.x, fToX(it.f_lo)), xb = Math.min(p.x + p.w, fToX(it.f_hi));
    const w = Math.max(3 * dpr, xb - xa), x = xb - xa < 3 * dpr ? (xa + xb) / 2 - 1.5 * dpr : xa;
    sctx.fillStyle = catColor(it.alert ? "alert" : it.category, 0.16);
    sctx.fillRect(x, p.y, w, p.h);
    sctx.strokeStyle = catColor(it.alert ? "alert" : it.category, 0.9);
    sctx.strokeRect(x + 0.5, p.y + 0.5, w, p.h - 1);
  }
  for (const it of items) {
    const xa = Math.max(p.x, fToX(it.f_lo)), xb = Math.min(p.x + p.w, fToX(it.f_hi));
    sctx.fillStyle = catColor(it.alert ? "alert" : it.category, 0.9);
    sctx.fillRect(xa, p.y + p.h - 4 * dpr, Math.max(2 * dpr, xb - xa), 3 * dpr);
  }
  // tags, strongest first, skipping any that would overlap
  const placed = [];
  sctx.font = `${10 * dpr}px ui-monospace, Consolas, monospace`;
  sctx.textBaseline = "middle"; sctx.textAlign = "left";
  const byStrength = [...items].sort((a, b) => (b.alert ? 1 : 0) - (a.alert ? 1 : 0) || b.rank - a.rank || a.sortF - b.sortF);
  // tags sit in up to 4 lanes along the top of the plot, with a thin leader to the peak
  const lanes = 4;
  for (const it of byStrength) {
    // signals folded into one row in the list share one tag here
    if (!it.alert && it.id !== focus && placed.some((r) => r.label === it.label) &&
        items.filter((o) => o.label === it.label).length >= GROUP_MIN) continue;
    sctx.globalAlpha = it.state === "on" ? 1 : 0.45;
    const x = fToX(it.f);
    const text = shortLabel(it.label);
    const tw = sctx.measureText(text).width + 10 * dpr;
    const lx = Math.min(Math.max(p.x + 2, x - tw / 2), p.x + p.w - tw - 2);
    let lane = -1;
    for (let k = 0; k < lanes; k++) {
      if (!placed.some((r) => r.lane === k && lx < r.x + r.w + 4 * dpr && lx + tw + 4 * dpr > r.x)) { lane = k; break; }
    }
    if (lane < 0) continue;
    const y = p.y + (11 + 17 * lane) * dpr;
    placed.push({ x: lx, w: tw, lane, label: it.label });
    const col = catColor(it.alert ? "alert" : it.category);
    const peakY = Math.max(y + 8 * dpr, dbToY(it.peak_db) - 3 * dpr);
    sctx.strokeStyle = catColor(it.alert ? "alert" : it.category, 0.35);
    sctx.setLineDash([2 * dpr, 3 * dpr]);
    sctx.beginPath(); sctx.moveTo(x, y + 7 * dpr); sctx.lineTo(x, peakY); sctx.stroke();
    sctx.setLineDash([]);
    sctx.fillStyle = it.id === focus ? "rgba(30,38,44,0.95)" : "rgba(7,9,11,0.88)";
    sctx.fillRect(lx, y - 7 * dpr, tw, 14 * dpr);
    sctx.fillStyle = col;
    sctx.fillRect(lx, y - 7 * dpr, 2 * dpr, 14 * dpr);
    sctx.fillStyle = it.id === focus ? "#ffffff" : "#dfe6ea";
    sctx.fillText(text, lx + 6 * dpr, y);
  }
  sctx.globalAlpha = 1;
}

function shortLabel(label) {
  return label
    .replace(/^Over-the-air TV station \(RF channel (\d+)\)/, "TV ch $1")
    .replace(/^FM radio station (near )?/, "FM ")
    .replace(/^Cell tower \((.+?)( band)?\)$/, "Cell $1")
    .replace(/^5G cell tower \((.+)\)$/, "5G $1")
    .replace(/^Wi-Fi networks \+ Bluetooth.*/, "Wi-Fi + Bluetooth")
    .replace(/^Smart meters & IoT devices.*/, "Smart meters / IoT")
    .replace(/^Radar asking planes to identify.*/, "Radar interrogation")
    .replace(/^Key fobs, garage remotes.*/, "Key fobs / remotes")
    .replace(/^Wireless sensors & remotes.*/, "433 sensors")
    .replace(/^Aircraft navigation beacon/, "Nav beacon")
    .replace(/^SiriusXM satellite radio/, "SiriusXM")
    .replace(/^Airport weather radar.*/, "Airport wx radar")
    .replace(/^Signal in GPS band \((.+)\)/, "⚠ GPS $1 signal")
    .replace(/^Air traffic control radio/, "ATC")
    .replace(/^Aircraft transponders \/ ADS-B \(1090\)/, "Aircraft (ADS-B)")
    .replace(/^Unidentified signal at /, "? ")
    .replace(/^Broad activity in the (.+) band$/, "$1 (broad)")
    .replace(/^Broad activity \((.+)\)$/, "$1 (broad)")
    .replace(/^Narrow signal in the TV band \(RF channel (\d+)\)/, "? in TV ch $1")
    .replace(/^Possible weak station near (near )?/, "FM? ")
    .replace(/^Possible receiver spur \((.+) band\)/, "Spur? $1")
    .slice(0, 28);
}

function signalAt(hz) {
  if (!S.signals) return null;
  const pad = S.meta.bin_hz * 2;
  let best = null;
  for (const it of visible()) {
    if (it.state === "recent" || hz < it.f_lo - pad || hz > it.f_hi + pad) continue;
    if (!best || it.bw < best.bw) best = it;
  }
  return best;
}

function bandAt(hz) {
  const mhz = hz / 1e6;
  const b = S.guide.bands.find((b) => mhz >= b.lo && mhz <= b.hi);
  return b ? b.name : "";
}

function drawColorbar() {
  const c = cbar.getContext("2d"), h = cbar.height;
  for (let y = 0; y < h; y++) {
    const i = Math.round(255 * (1 - y / Math.max(1, h - 1))) * 3;
    c.fillStyle = `rgb(${LUT[i]},${LUT[i + 1]},${LUT[i + 2]})`;
    c.fillRect(0, y, cbar.width, 1);
  }
  $("cb-max").textContent = S.dbMax;
  $("cb-min").textContent = S.dbMin;
}

// ------------------------------------------------------------------ interaction
const readout = $("readout");
spec.addEventListener("mousemove", (e) => {
  const r = spec.getBoundingClientRect(), x = e.clientX - r.left;
  S.hoverX = x;
  if (S.sel && S.sel.dragging) S.sel.x1 = x;
  S.dirty = true;
  if (!S.meta || !S.live) return;
  const f = xToF(x);
  if (f < fStart() || f > fStart() + fSpan()) { readout.hidden = true; return; }
  const i = Math.min(S.meta.n - 1, Math.max(0, Math.floor((f - fStart()) / S.meta.bin_hz)));
  const v = (a) => (a && !Number.isNaN(a[i]) ? a[i].toFixed(1) : "—");
  const sig = signalAt(f), band = bandAt(f);
  let extra = "";
  if (sig) extra = `<br><span class="b" style="color:${catColor(sig.alert ? "alert" : sig.category)}">${esc(sig.label)}</span>` +
    `<br><span class="m">${sig.behavior_text} · ${sig.strength} · ${sig.confidence.toLowerCase()} confidence</span>`;
  else if (band) extra = `<br><span class="b">${band} band (nothing strong here right now)</span>`;
  readout.innerHTML = `<span class="f">${fmtF(f)}</span>  live ${v(S.live)}  avg ${v(S.avg)}  max ${v(S.max)} dB` + extra;

  readout.hidden = false;
  const left = x + 14 + readout.offsetWidth > r.width ? x - readout.offsetWidth - 10 : x + 14;
  readout.style.left = left + "px";
  readout.style.top = Math.max(4, e.clientY - r.top - 36) + "px";
});
spec.addEventListener("mouseleave", () => { S.hoverX = null; readout.hidden = true; S.dirty = true; });
spec.addEventListener("click", (e) => {
  if (!S.meta) return;
  const r = spec.getBoundingClientRect();
  const sig = signalAt(xToF(e.clientX - r.left));
  if (sig && !(S.sel && S.sel.f0 !== undefined)) { selectSignal(sig.id, true); }
});
spec.addEventListener("mousedown", (e) => {
  const r = spec.getBoundingClientRect(), x = e.clientX - r.left;
  S.sel = { x0: x, x1: x, dragging: true };
});
window.addEventListener("mouseup", () => {
  if (!S.sel || !S.sel.dragging) return;
  if (Math.abs(S.sel.x1 - S.sel.x0) < 6 || !S.meta) { S.sel = null; $("sweep-sel").hidden = true; S.dirty = true; return; }
  let f0 = xToF(Math.min(S.sel.x0, S.sel.x1)), f1 = xToF(Math.max(S.sel.x0, S.sel.x1));
  f0 = Math.max(fStart(), f0); f1 = Math.min(fStart() + fSpan(), f1);
  S.sel = { f0, f1 };
  const btn = $("sweep-sel");
  btn.hidden = !(S.status && S.status.can_retune);
  btn.textContent = `Sweep ${Math.floor(f0 / 1e6)}–${Math.ceil(f1 / 1e6)} MHz`;
  S.dirty = true;
});

function zoomTo(f0, f1) {
  let lo = Math.max(0, Math.floor(f0 / 1e6)), hi = Math.ceil(f1 / 1e6);
  if (hi - lo < 2) hi = lo + 2;
  const span = hi - lo;
  // pick an RBW that gives roughly 1000-4000 bins
  const bws = [10000, 25000, 50000, 100000, 250000, 500000, 1000000];
  const bw = bws.find((b) => (span * 1e6) / b <= 4000) || 1000000;
  setControls({ f_min_mhz: lo, f_max_mhz: hi, bin_width_hz: bw });
  applyConfig();
}
$("sweep-sel").onclick = () => {
  if (!S.sel || S.sel.f0 === undefined) return;
  zoomTo(S.sel.f0, S.sel.f1);
};

function setControls(p) {
  if (p.f_min_mhz !== undefined) $("fmin").value = p.f_min_mhz;
  if (p.f_max_mhz !== undefined) $("fmax").value = p.f_max_mhz;
  if (p.bin_width_hz !== undefined) {
    const sel = $("bw");
    if (![...sel.options].some((o) => +o.value === p.bin_width_hz)) sel.add(new Option(fmtF(p.bin_width_hz), p.bin_width_hz));
    sel.value = p.bin_width_hz;
  }
  if (p.lna_db !== undefined) $("lna").value = p.lna_db;
  if (p.vga_db !== undefined) $("vga").value = p.vga_db;
  if (p.amp !== undefined) $("amp").checked = p.amp;
}

for (const id of ["fmin", "fmax", "bw", "lna", "vga", "amp", "preset"]) {
  $(id).addEventListener("focus", () => (S.editing = true));
  $(id).addEventListener("input", () => (S.editing = true));
}
$("preset").onchange = () => {
  const v = $("preset").value;
  if (!v) return;
  const [a, b, w] = v.split(",").map(Number);
  setControls({ f_min_mhz: a, f_max_mhz: b, bin_width_hz: w });
};

async function applyConfig() {
  const body = {
    f_min_mhz: +$("fmin").value, f_max_mhz: +$("fmax").value, bin_width_hz: +$("bw").value,
    lna_db: +$("lna").value, vga_db: +$("vga").value, amp: $("amp").checked,
  };
  const btn = $("apply");
  btn.disabled = true; btn.textContent = "Retuning…";
  try {
    const r = await fetch("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    setControls(j.params);
    S.editing = false;
    $("preset").value = "";
  } catch (err) {
    showBanner("Retune failed: " + err.message, true);
    setTimeout(() => showBanner(""), 5000);
  } finally {
    btn.disabled = false; btn.textContent = "Apply & retune";
  }
}
$("apply").onclick = applyConfig;

function setRange(lo, hi) {
  S.dbMin = lo; S.dbMax = hi;
  $("dbmin").value = lo; $("dbmax").value = hi;
  drawColorbar(); S.dirty = true;
}
$("dbmin").onchange = () => setRange(+$("dbmin").value, Math.max(+$("dbmin").value + 5, S.dbMax));
$("dbmax").onchange = () => setRange(Math.min(S.dbMin, +$("dbmax").value - 5), +$("dbmax").value);
function autoScale() {
  if (!S.live) return;
  const v = Array.from(S.live).filter((x) => !Number.isNaN(x)).sort((a, b) => a - b);
  if (!v.length) return;
  const lo = Math.floor((v[Math.floor(v.length * 0.1)] - 6) / 5) * 5;
  const hi = Math.ceil((v[v.length - 1] + 6) / 5) * 5;
  setRange(lo, Math.max(hi, lo + 20));
}
$("auto").onclick = autoScale;
function resetTraces() { S.avg = null; S.max = null; S.dirty = true; }
$("reset").onclick = resetTraces;
function togglePause() {
  S.paused = !S.paused;
  $("pause").textContent = S.paused ? "Resume waterfall" : "Pause waterfall";
  $("pause").classList.toggle("active", S.paused);
}
$("pause").onclick = togglePause;
for (const [id, key] of [["t-live", "live"], ["t-avg", "avg"], ["t-max", "max"], ["t-bands", "bands"], ["t-sigs", "sigs"]]) {
  $(id).onchange = () => { S.show[key] = $(id).checked; S.dirty = true; };
}
$("record").onclick = async () => {
  const on = !(S.status && S.status.recording);
  await fetch("/api/record", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on }) });
};
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.code === "Space" && e.target.classList.contains("chip")) return;   // Space presses the chip
  if (e.code === "Space") { e.preventDefault(); togglePause(); }
  else if (e.key === "a" || e.key === "A") autoScale();
  else if (e.key === "r" || e.key === "R") resetTraces();
  else if (e.key === "Escape") { S.sel = null; $("sweep-sel").hidden = true; S.dirty = true; }
});

// ------------------------------------------------------------------ On the air
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function fmtBw(hz) { return hz >= 1e6 ? `${(hz / 1e6).toFixed(hz >= 1e7 ? 0 : 1)} MHz` : `${Math.round(hz / 1e3)} kHz`; }
function fmtFreq(it) {
  const res = S.meta ? S.meta.raw_bin_hz : 1e6;
  return it.band ? `${(it.f_lo / 1e6).toFixed(0)}–${(it.f_hi / 1e6).toFixed(0)} MHz`
                 : res <= 50e3 ? `${(it.f / 1e6).toFixed(3)} MHz` : `${(it.f / 1e6).toFixed(1)} MHz`;
}

function onSignals(snap) {
  if (S.bgWatch && snap.background && snap.background.state === "learned") { S.bgWatch = false; bgJustLearned = Date.now() + 20000; }
  S.signals = snap;
  if (!(S.status && S.status.listen)) {     // remember stations for the FM ◀ ▶ buttons, across retunes
    for (const it of snap.items) if (it.active && it.confidence !== "Low" && fmOf(it)) S.fmStations.add(fmOf(it));
  }
  S.view = air.update(snap, Date.now(), (from, to) => { if (S.selId === from) S.selId = to; if (S.hoverId === from) S.hoverId = to; });
  renderBackground(snap.background);
  S.dirty = true;
  renderAir();
}

function selectSignal(id, scroll) {
  S.selId = S.selId === id ? null : id;
  renderAir();
  S.dirty = true;
  if (scroll && S.selId !== null) {
    const el = document.querySelector(`.sig[data-id="${id}"]`);
    if (el) el.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
}

// Signals that pass the category chips. Alerts always do.
const visible = () => S.view.filter((it) => !S.onlyCats.size || it.alert || S.onlyCats.has(it.category));

// Three or more rows with the same name fold into one, so a busy band is one steady line.
const GROUP_MIN = 3;

// What Listen would tune to for this signal, or null if it isn't something we can play.
function canHear(it) {
  if (it.f > 162.39e6 && it.f < 162.56e6) return { mode: "noaa" };
  const fm = fmOf(it);
  return fm ? { mode: "fm", mhz: fm } : null;
}
function fmOf(it) {
  const m = /^(?:FM radio station|Possible weak station near) (\d+\.\d) FM$/.exec(it.label);
  return m ? +m[1] : null;
}

function sigRow(it) {
  const col = catColor(it.alert ? "alert" : it.category), sel = it.id === S.selId;
  const ago = it.last_seen_s < 60 ? `${Math.max(10, Math.ceil(it.last_seen_s / 10) * 10)} s` : `${Math.round(it.last_seen_s / 60)} min`;
  const when = it.state === "on" ? `<span class="dot-live"></span>${it.behavior_text}`
    : it.state === "quiet" ? `<span class="dot-live quiet"></span>quiet now` : `last heard ${ago} ago`;
  let html = `<div class="sig${sel ? " sel" : ""}${it.state === "on" ? "" : it.state === "quiet" ? " quiet" : " off"}" data-id="${it.id}" style="--c:${col}">
    <div class="top"><span class="name">${esc(it.label)}</span><span class="conf ${it.confidence}">${it.confidence}</span></div>
    <div class="meta">${fmtFreq(it)} · ${when} · ${it.strength}</div>`;
  if (sel) {
    html += `<div class="more">${esc(it.desc)}
      <div class="lbl">Why we think so</div>
      <ul>${it.why.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>
      <div class="lbl">Measured</div>
      <div>${fmtBw(it.bw)} wide · ${it.snr_db.toFixed(0)} dB above the noise · on ${Math.round(it.presence * 100)}% of the last 20 s</div>
      <div class="acts" style="margin-top:8px">
        <button data-act="zoom" data-id="${it.id}" ${S.status && S.status.can_retune ? "" : "disabled"}>Zoom in</button>
        ${S.status && S.status.can_listen && canHear(it) ? `<button data-act="listen" data-id="${it.id}">▶ Listen</button>` : ""}
      </div></div>`;
  }
  return html + `</div>`;
}

function groupRow(key, list) {
  const open = S.openGroups.has(key) || list.some((it) => it.id === S.selId);
  const on = list.filter((it) => it.state === "on").length;
  const lo = Math.min(...list.map((it) => it.sortF)) / 1e6, hi = Math.max(...list.map((it) => it.sortF)) / 1e6;
  return `<div class="sig fold${on ? "" : " quiet"}" data-group="${esc(key)}" style="--c:${catColor(list[0].category)}">
    <div class="top"><span class="name">${open ? "▾" : "▸"} ${esc(list[0].label)}</span><span class="n">×${list.length}</span></div>
    <div class="meta">${lo.toFixed(1)}–${hi.toFixed(1)} MHz · ${on ? `<span class="dot-live"></span>${on} on now` : `<span class="dot-live quiet"></span>quiet now`}</div>
  </div>` + (open ? `<div class="folded">${list.map(sigRow).join("")}</div>` : "");
}

const setHtml = (id, html) => setHtmlEl($(id), html);
function setHtmlEl(el, html) {   // leave the page alone when nothing changed
  if (el._html === html) return;
  const cat = el.contains(document.activeElement) ? document.activeElement.dataset.cat : undefined;
  el._html = html; el.innerHTML = html;
  const again = cat && el.querySelector(`[data-cat="${cat}"]`);
  if (again) again.focus({ preventScroll: true });   // keep keyboard focus on a category chip
}

function renderAir() {
  const snap = S.signals;
  if (!snap) return;
  const cats = S.guide.categories;

  setHtml("air-alerts", snap.alerts.map((a) =>
    `<div class="alert" data-id="${a.id}"><b>⚠ ${esc(a.label)} · ${(a.f / 1e6).toFixed(1)} MHz</b><span>${esc(a.text)}</span></div>`).join(""));
  const note = $("air-note");
  note.hidden = !snap.note; note.textContent = snap.note || "";

  const live = S.view.filter((it) => it.state !== "recent");
  const order = Object.keys(cats), rankOf = (c) => (order.indexOf(c) + 1 || 99);
  const sorted = (list) => [...new Set(list)].sort((a, b) => rankOf(a) - rankOf(b));
  // a chip that's switched on stays, even when nothing in its category is on the air
  setHtml("air-summary", sorted([...live.map((it) => it.category), ...S.onlyCats]).map((c) =>
    `<button class="chip" data-cat="${esc(c)}" aria-pressed="${S.onlyCats.has(c)}" title="Show only this"><i style="background:${catColor(c)}"></i>${esc((cats[c] || {}).label || c)} <em>${live.filter((it) => it.category === c).length}</em></button>`).join("") +
    (S.onlyCats.size ? `<button class="chip all" data-cat="">Show all</button>` : ""));

  const listed = visible().filter((it) => it.state !== "recent");
  const sections = sorted(listed.map((it) => it.category)).map((c) => [c, `<div class="grp"><i style="background:${catColor(c)}"></i>${esc((cats[c] || {}).label || c)}</div>`,
    listed.filter((it) => it.category === c)]);
  const recent = S.showRecent ? visible().filter((it) => it.state === "recent") : [];
  if (recent.length) sections.push(["_recent", `<div class="grp">Recently heard</div>`, recent]);
  if (!sections.length) {
    setHtml("air-list", S.onlyCats.size ? `<p class="hint empty">Nothing in the selected categories right now.</p>`
      : `<p class="hint empty">Nothing above the noise floor yet. Signals appear after a few sweeps.</p>`);
    return;
  }
  let html = "";
  for (const [cat, head, list] of sections) {
    html += head;
    list.sort((a, b) => a.sortF - b.sortF);
    const done = new Set();
    for (const it of list) {
      const same = list.filter((o) => o.label === it.label && !o.alert);
      if (it.alert || same.length < GROUP_MIN) { html += sigRow(it); continue; }
      if (done.has(it.label)) continue;
      done.add(it.label);
      html += groupRow(cat + "|" + it.label, same);
    }
  }
  setHtml("air-list", html);
}

$("air-summary").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-cat]");
  if (!b) return;
  const c = b.dataset.cat;
  if (!c) S.onlyCats.clear();
  else if (!S.onlyCats.delete(c)) S.onlyCats.add(c);
  renderAir(); S.dirty = true;
});
$("air-list").addEventListener("click", (e) => {
  const act = e.target.closest("button[data-act]");
  if (act) {
    e.stopPropagation();
    const it = S.view.find((x) => x.id === +act.dataset.id);
    if (it && act.dataset.act === "listen") { listen(canHear(it)); return; }
    if (it && act.dataset.act === "zoom") {
      const pad = Math.max(it.f_hi - it.f_lo, 1e6) * 1.5;
      zoomTo(it.f_lo - pad, it.f_hi + pad);
    }
    return;
  }
  const row = e.target.closest(".sig");
  if (row && row.dataset.group !== undefined) {
    const key = row.dataset.group, inside = S.view.some((it) => it.id === S.selId && key.endsWith("|" + it.label));
    if (S.openGroups.has(key) || inside) { S.openGroups.delete(key); if (inside) S.selId = null; } else S.openGroups.add(key);
    renderAir(); S.dirty = true;
    return;
  }
  if (row) selectSignal(+row.dataset.id);
});
$("air-list").addEventListener("mouseover", (e) => {
  const row = e.target.closest(".sig");
  const id = row && row.dataset.id ? +row.dataset.id : null;
  if (id !== S.hoverId) { S.hoverId = id; S.dirty = true; }
});
$("air-list").addEventListener("mouseleave", () => { S.hoverId = null; S.dirty = true; });
$("air-alerts").addEventListener("click", (e) => {
  const a = e.target.closest(".alert");
  if (a) selectSignal(+a.dataset.id, true);
});
$("t-recent").onchange = () => { S.showRecent = $("t-recent").checked; renderAir(); };

// ------------------------------------------------------------------ receiver background (spurs)
let bgSetup = false, bgJustLearned = 0;
function renderBackground(bg) {
  const box = $("bg-box");
  if (!bg || !(S.status && S.status.source === "hackrf")) { box.innerHTML = ""; box.className = "bgbox"; return; }
  const key = JSON.stringify(bg) + bgSetup + (Date.now() < bgJustLearned);
  if (box.dataset.key === key) return;   // don't rebuild (and lose clicks) when nothing changed
  box.dataset.key = key;
  box.className = "bgbox" + (bg.state === "none" ? " warn" : "");
  if (bg.state === "learning") {
    box.innerHTML = `<b>Learning receiver background…</b> keep the antenna disconnected.
      <div class="bar"><i style="width:${Math.round(bg.progress * 100)}%"></i></div>`;
  } else if (bg.state === "learned") {
    box.innerHTML = (Date.now() < bgJustLearned ? `<b style="color:var(--green)">Done. Reconnect the antenna now.</b><br>` : "") +
      `<b>Receiver background learned</b> for this range: ${bg.spurs} internal spur${bg.spurs === 1 ? "" : "s"} filtered` +
      (bg.hidden ? ` (${bg.hidden} hidden right now)` : "") + `.
      <div class="acts"><button data-bg="setup">Re-learn</button><button data-bg="clear">Clear</button></div>`;
  } else if (bgSetup) {
    box.innerHTML = `<b>Learn this radio's internal spurs</b>
      <ol><li>Unscrew the antenna (or fit a 50 Ω terminator).</li><li>Click <b>Start</b>. It takes about 10 seconds.</li><li>Reconnect the antenna.</li></ol>
      <div class="acts"><button data-bg="learn" class="primary">Start</button><button data-bg="cancel">Cancel</button></div>`;
  } else {
    box.innerHTML = `<b>Receiver background not learned</b> for this range. Steady, narrow signals may be the HackRF's own internal spurs rather than real transmitters.
      <div class="acts"><button data-bg="setup">Learn background…</button></div>`;
  }
}
$("bg-box").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-bg]");
  if (!b) return;
  const act = b.dataset.bg;
  if (act === "setup") { bgSetup = true; }
  else if (act === "cancel") { bgSetup = false; }
  else {
    const r = await fetch("/api/background", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: act }) }).then((r) => r.json());
    bgSetup = false;
    if (act === "learn") S.bgWatch = true;
    renderBackground(r.background);
    return;
  }
  renderBackground((S.signals && S.signals.background) || { state: "none" });
});

// ------------------------------------------------------------------ listen
const player = { ctx: null, gain: null, ws: null, next: 0, rate: 25000, channels: 1, turn: 0 };
const LEAD_S = 0.3;      // audio queued ahead, to ride out hiccups

function playPcm(buf) {
  const { ctx, gain, rate, channels } = player;
  if (!ctx) return;
  const pcm = new Int16Array(buf), n = pcm.length / channels, out = ctx.createBuffer(channels, n, rate);
  for (let c = 0; c < channels; c++) {
    const ch = out.getChannelData(c);
    for (let i = 0; i < n; i++) ch[i] = pcm[i * channels + c] / 32768;
  }
  const now = ctx.currentTime;
  if (player.next < now + 0.02) player.next = now + LEAD_S;      // starting, or ran dry
  if (player.next > now + 1.5) return;                           // fell behind (tab slept): skip ahead
  const src = ctx.createBufferSource();
  src.buffer = out; src.connect(gain); src.start(player.next);
  player.next += out.duration;
}
function stopAudio() {
  if (player.ws) { player.ws.onclose = null; player.ws.close(); player.ws = null; }
  if (player.ctx) { player.ctx.close(); player.ctx = null; }
}
// what: {mode: "noaa"} or {mode: "fm", mhz}; null stops
async function listen(what) {
  const turn = ++player.turn;                  // a newer click wins over one still in progress
  if (player.ws) { player.ws.onclose = null; player.ws.close(); player.ws = null; }
  if (!what) stopAudio();
  else {
    if (!player.ctx && what.mode !== "board") {
      // created inside the click, or the browser won't let it make sound
      player.ctx = new AudioContext();
      player.gain = player.ctx.createGain();
      player.gain.gain.value = +$("listen-vol").value;
      player.gain.connect(player.ctx.destination);
    }
    player.next = 0;
    if (what.mode === "fm") $("fm-mhz").value = what.mhz.toFixed(1);
    $("listen-hint").textContent = "Switching the radio over…";
  }
  try {
    if (what && what.mode === "board") stopAudio();
    const j = await postListen(what ? { on: true, ...what } : { on: false });
    if (turn !== player.turn || !what || !j.audio_rate) return;
    player.rate = j.audio_rate; player.channels = j.channels;
    const ws = player.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/audio`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = (ev) => playPcm(ev.data);
    ws.onclose = stopAudio;
  } catch (err) {
    if (turn !== player.turn) return;
    stopAudio();
    showBanner("Couldn't listen: " + err.message, true);
    S.holdBanner = Date.now() + 6000;
  } finally { if (turn === player.turn && S.status) renderListen(S.status); }
}
async function postListen(body) {
  const r = await fetch("/api/listen", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}
$("board-go").onclick = () => listen(S.status && S.status.listen && S.status.listen.mode === "board" ? null : { mode: "board" });
const listening = (mode) => !!(S.status && S.status.listen && S.status.listen.mode === mode && player.ctx);
$("listen").onclick = () => listen(listening("noaa") ? null : { mode: "noaa" });
const fmTyped = () => Math.round(Math.min(107.9, Math.max(87.9, +$("fm-mhz").value || 98.7)) * 10) / 10;
$("fm-play").onclick = () => listen(listening("fm") && fmTyped() === S.status.listen.mhz ? null : { mode: "fm", mhz: fmTyped() });
$("fm-mhz").addEventListener("keydown", (e) => { if (e.key === "Enter") listen({ mode: "fm", mhz: fmTyped() }); });
$("fm-mhz").addEventListener("input", () => S.status && renderListen(S.status));
function fmStep(dir) {
  // stations the last sweep identified; with none, just step one channel
  const known = [...new Set(S.fmStations)].sort((a, b) => a - b), at = fmTyped();
  const next = dir > 0 ? known.find((f) => f > at + 0.05) ?? known[0]
                       : [...known].reverse().find((f) => f < at - 0.05) ?? known[known.length - 1];
  const mhz = next ?? Math.round((at + 0.2 * dir) * 10) / 10;
  $("fm-mhz").value = Math.min(107.9, Math.max(87.9, mhz)).toFixed(1);
  if (listening("fm")) listen({ mode: "fm", mhz: fmTyped() });
  else if (S.status) renderListen(S.status);
}
$("fm-prev").onclick = () => fmStep(-1);
$("fm-next").onclick = () => fmStep(1);
$("listen-vol").oninput = () => { if (player.gain) player.gain.gain.value = +$("listen-vol").value; };
$("listen-ch").onchange = () => {
  const v = $("listen-ch").value;
  postListen({ on: true, mode: "noaa", mhz: v ? +v : null }).catch(() => {});
};

const setText = (id, t) => { if ($(id).textContent !== t) $(id).textContent = t; };
function renderListen(s) {
  const L = s.listen, fm = L && L.mode === "fm", noaa = L && L.mode === "noaa";
  $("listen-box").hidden = !s.can_listen;
  const board = L && L.mode === "board";
  $("listen-on").hidden = !L || board;
  $("board").hidden = !board;
  setText("board-go", board ? "■ Stop the board" : "♪ What's playing on every station");
  $("board-go").classList.toggle("active", !!board);
  // it tours the stations the sweep found, so it needs an FM sweep first
  const p = s.params, onFm = !!p && p.f_min_mhz >= 80 && p.f_max_mhz <= 115 && p.f_min_mhz < 108 && p.f_max_mhz > 88;
  $("board-go").disabled = !board && !onFm;
  setText("listen-hint", board ? "Runs until you stop it, even with this page closed. The sweep is paused."
    : (onFm ? "" : "To see what's playing on every station, choose the FM broadcast preset and click Apply & retune. ") + "Listening pauses the sweep.");
  setText("listen", noaa && player.ctx ? "■ Stop NOAA" : "▶ NOAA Weather Radio");
  $("listen").classList.toggle("active", !!noaa);
  const stopFm = fm && player.ctx && fmTyped() === L.mhz;
  setText("fm-play", stopFm ? "■ Stop" : "Play");
  $("fm-play").classList.toggle("active", !!stopFm);
  $("fm-card").hidden = !fm;
  $("listen-ch-row").hidden = !noaa;
  if (!L) return;
  if (board) { renderBoard(L); return; }
  let t = "Tuning in…";
  if (fm) t = renderFm(L);
  else {
    const sel = $("listen-ch");
    if (sel.options.length === 1) for (const c of L.channels) sel.add(new Option("", c.mhz));
    L.channels.forEach((c, i) => {
      const text = `${c.mhz.toFixed(3)} MHz${c.db >= 8 ? ` · ${Math.round(c.db)} dB` : ""}`;
      if (sel.options[i + 1].textContent !== text) sel.options[i + 1].textContent = text;
    });
    if (document.activeElement !== sel) sel.value = L.auto ? "" : String(L.channel_mhz);
    if (L.channel_mhz !== null) {
      t = L.heard ? `Hearing ${L.channel_mhz.toFixed(3)} MHz, ${Math.round(L.level_db)} dB above the noise.`
        : L.auto ? "No NOAA station heard on any channel. Check the antenna, or move it near a window."
        : `Nothing heard on ${L.channel_mhz.toFixed(3)} MHz.`;
    }
  }
  if (L.clip_pct >= 1) t += " The signal is overloading the radio; stop, lower LNA or VGA, and try again.";
  setText("listen-now", t);
}

function renderBoard(L) {
  const titled = L.stations.filter((r) => r.title);
  setText("board-sum", !L.stations.length ? (L.state === "starting" ? "Tuning in…" : "Reading the first stations…")
    : `${L.stations.length} stations, ${titled.length} with a song · ${L.songs_logged} logged this session`);
  setText("board-pos", `Stop ${L.stop} of ${L.stops}, around ${L.center_mhz.toFixed(1)} MHz` +
    (L.lap_s ? ` · last full round took ${L.lap_s < 90 ? L.lap_s + " s" : Math.round(L.lap_s / 60) + " min"}` : ""));
  $("board-log").hidden = !L.songs_logged;
  const warn = [];
  if (!L.known) warn.push("No stations from the sweep yet, so this is checking the whole band. For faster rounds, let the FM sweep run about 15 seconds first.");
  if (L.loss_pct >= 1) warn.push(`Losing ${L.loss_pct}% of the signal, so data will be patchy. Close other heavy programs, or plug the HackRF straight into the PC.`);
  if (L.clip_pct >= 1) warn.push("Strong signals are overloading the radio. Stop, lower LNA or VGA, click Apply & retune, and start again.");
  if (L.log_error) warn.push(L.log_error);
  $("board-warn").hidden = !warn.length;
  setText("board-warn", warn.join(" "));
  const time = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const ago = (r) => r.now ? `<span class="dot-live"></span>now` : r.age_s < 60 ? `${Math.max(10, Math.floor(r.age_s / 10) * 10)} s ago` : `${Math.round(r.age_s / 60)} min ago`;
  setHtml("board-rows", L.stations.map((r) => {
    const quiet = r.now && !r.pi ? "Reading…" : !r.pi ? "No readable station data" : r.now ? "Reading…" : "No title sent";
    const playing = r.title ? `<b>${esc(r.title)}</b>${r.artist ? `<span>${esc(r.artist)}</span>` : ""}`
      : r.text ? `<i>${esc(r.text)}</i>` : `<i class="dim">${quiet}</i>`;
    return `<tr class="${r.now ? "now" : ""}">
      <td class="mhz">${r.mhz.toFixed(1)}</td>
      <td><b>${esc(r.call_sign || r.name || "—")}</b><span>${esc([r.call_sign ? r.name : "", r.genre].filter(Boolean).join(" · "))}</span></td>
      <td>${playing}</td><td class="dim">${r.t ? time(r.t) : ""}</td>
      <td class="dim" title="${r.good_pct}% of its data arrived intact">${r.age_s === null ? "" : ago(r)}</td>
      <td><button data-mhz="${r.mhz}" aria-label="Listen to ${r.mhz.toFixed(1)}">▶</button></td></tr>`;
  }).join(""));
}
$("board-rows").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-mhz]");
  if (b) listen({ mode: "fm", mhz: +b.dataset.mhz });
});

function renderFm(L) {
  const r = L.rds;
  setText("fm-name", `${L.mhz.toFixed(1)}${r.call_sign ? " " + r.call_sign : ""}`);
  setText("fm-tags", [r.name, r.genre, L.stereo ? "stereo" : "mono"].filter(Boolean).join(" · "));
  setText("fm-song", r.title ? `♪ ${r.title}${r.artist ? " — " + r.artist : ""}` : "");
  // the free text usually repeats the song; only show it when it says something else
  const said = r.title && r.text.includes(r.title) && (!r.artist || r.text.includes(r.artist));
  setText("fm-text", r.text && !said ? r.text : "");
  $("fm-hist").hidden = r.songs.length < 2;
  setHtmlEl($("fm-hist").querySelector("ul"), [...r.songs].reverse().map((x) =>
    `<li>${new Date(x.t * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })} ${esc(x.title)}${x.artist ? " — " + esc(x.artist) : ""}</li>`).join(""));
  if (L.state === "starting") return "Tuning in…";
  if (!L.heard) return "Mostly static here. Try another station or move the antenna.";
  if (!r.locked) return "Looking for station data…";
  if (r.good_pct < 60) return `Station data is weak (${r.good_pct}% readable), so names may take a while.`;
  return r.title || r.text ? "" : "Station data found. Titles can take up to a minute, and some stations don't send them.";
}

// ------------------------------------------------------------------ status
function showBanner(text, bad) {
  const b = $("banner");
  b.hidden = !text; b.textContent = text || "";
  b.classList.toggle("bad", !!bad);
}
function pill(id, cls, text) {
  const el = $(id);
  el.classList.remove("ok", "warn", "bad");
  if (cls) el.classList.add(cls);
  if (text !== undefined) el.querySelector("em").textContent = text;
}

function onStatus(s) {
  S.status = s;
  pill("p-src", null, s.source + (s.file ? ` · ${s.file}` : ""));
  renderListen(s);
  const st = s.stale && s.state === "running" ? "stalled" : s.state;
  pill("p-state", st === "running" || st === "listening" ? "ok" : st === "starting" ? "warn" : "bad", st);
  $("p-rate").textContent = s.sweep_rate ? s.sweep_rate.toFixed(1) : "—";
  $("p-swarm").hidden = !s.swarm_notebook;
  const rec = $("p-rec");
  rec.hidden = !s.recording;
  if (s.recording) rec.querySelector("em").textContent = `${s.recording_mb} MB raw`;
  const rb = $("record");
  rb.textContent = s.recording ? "■ Stop recording" : "● Record sweeps";
  rb.classList.toggle("active", !!s.recording);
  $("rec-info").innerHTML = s.recording
    ? `Writing <code>${s.recording_file}</code>`
    : "Raw hackrf_sweep lines, gzip. Replay with <code>run.ps1 -Replay</code>.";

  const canTune = !!s.can_retune;
  for (const id of ["fmin", "fmax", "bw", "lna", "vga", "amp", "preset", "apply"]) $(id).disabled = !canTune;
  $("retune-hint").textContent = canTune ? "Drag across the spectrum to select a range." : `The ${s.source} source can't be retuned.`;
  if (s.params && !S.editing) setControls(s.params);
  if (!s.params) { for (const id of ["fmin", "fmax", "vga"]) $(id).value = ""; $("lna").value = ""; }

  if (s.state === "listening" && s.listen && s.listen.mode === "board") showBanner("");
  else if (s.state === "listening") showBanner(`Listening to ${s.listen && s.listen.mode === "fm" ? s.listen.mhz.toFixed(1) + " FM" : "NOAA Weather Radio"}. The sweep is paused, so the spectrum below is frozen.`);
  else if (s.listen_error && s.listen_error !== S.shownListenError) {
    S.shownListenError = s.listen_error;
    showBanner("Stopped listening: " + s.listen_error, true);
    S.holdBanner = Date.now() + 12000;
  } else if (Date.now() < (S.holdBanner || 0)) { /* leave it up long enough to read */ }
  else if (s.state === "backoff" || s.state === "error") {
    const tail = (s.stderr_tail || []).slice(-3).join("\n");
    showBanner(`${s.message}${tail && !s.message.includes(tail) ? "\n" + tail : ""}`, true);
  } else if (s.state === "starting") showBanner("Starting hackrf_sweep…  " + (s.message || ""));
  else if (s.stale) showBanner("No sweeps for 5 s. The supervisor will restart hackrf_sweep if it has stalled.");
  else if (!$("banner").classList.contains("bad") || s.state === "running") showBanner("");
}

// ------------------------------------------------------------------ websocket
let retry = 500;
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { retry = 500; pill("p-link", "ok", "up"); };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const m = JSON.parse(ev.data);
      if (m.type === "meta") onMeta(m);
      else if (m.type === "status") onStatus(m);
      else if (m.type === "signals") onSignals(m);
    } else onFrame(ev.data);
  };
  ws.onclose = () => {
    pill("p-link", "bad", "down");
    showBanner("Lost connection to the dashboard server. Reconnecting…", true);
    setTimeout(connect, retry);
    retry = Math.min(retry * 2, 5000);
  };
}

fetch("/api/guide").then((r) => r.json()).then((g) => { S.guide = g; S.dirty = true; renderAir(); }).catch(() => {});
resize();
connect();
requestAnimationFrame(render);

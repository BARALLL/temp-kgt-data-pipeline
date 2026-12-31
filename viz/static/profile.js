// Lap profile: a 2D strip chart of the course unrolled along race progress.
// Top band: chosen metric per segment. Bottom band: collision-type mix per segment.
import { clamp, fmtNum } from "./util.js";

export function createProfile(canvas, { onHover, onSelect }) {
  const ctx = canvas.getContext("2d");
  let items = [], metric = "elevation", unit = "m";
  let x0 = 0, x1 = 1, yMin = 0, yMax = 1, hasBranch = false;
  let sel = -1, hov = -1, cursor = null, byId = new Map();
  let base = null;                       // cached static drawing
  const PAD = { l: 48, r: 14, t: 20, b: 18 };
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  const geom = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const mixH = hasBranch ? 26 : 18;
    return { w, h, mixTop: h - PAD.b - mixH, mixH, plotB: h - PAD.b - mixH - 6 };
  };
  const X = (v, g) => PAD.l + ((v - x0) / (x1 - x0 || 1)) * (g.w - PAD.l - PAD.r);
  const Y = (v, g) => g.plotB - ((v - yMin) / (yMax - yMin || 1)) * (g.plotB - PAD.t);

  function setData(list) {
    items = list; byId = new Map(list.map((d) => [d.id, d]));
    hasBranch = list.some((d) => d.branch);
    x0 = Math.min(...list.map((d) => d.x0)); x1 = Math.max(...list.map((d) => d.x1));
    if (!list.length) { x0 = 0; x1 = 1; }
    setMetric(metric);
  }
  function setMetric(m) {
    metric = m;
    const v = items.map((d) => d[m]).filter(Number.isFinite);
    const lo = v.length ? Math.min(...v) : 0, hi = v.length ? Math.max(...v) : 1;
    const span = Math.max(hi - lo, 1);
    yMin = m === "elevation" ? lo - span * 0.12 : 0;
    yMax = hi + span * 0.06;
    invalidate();
  }
  function invalidate() { base = null; draw(); }

  function drawBase(g, dpr) {
    base = document.createElement("canvas");
    base.width = canvas.width; base.height = canvas.height;
    const c = base.getContext("2d"); c.scale(dpr, dpr);
    const muted = css("--muted"), soft = css("--line-soft"), line = css("--profile-line");
    c.font = '12px "Barlow Semi Condensed", sans-serif'; c.lineWidth = 1;
    // horizontal scale
    const raw = (yMax - yMin) / 3, mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((k) => k * mag).find((s) => s >= raw) || raw;
    c.textAlign = "right"; c.textBaseline = "middle";
    for (let v = Math.ceil(yMin / step) * step; v <= yMax; v += step) {
      const y = Math.round(Y(v, g)) + 0.5;
      c.strokeStyle = soft; c.beginPath(); c.moveTo(PAD.l, y); c.lineTo(g.w - PAD.r, y); c.stroke();
      c.fillStyle = muted; c.fillText(`${fmtNum(v, 1)} ${unit}`, PAD.l - 6, y);
    }
    // lap position scale
    c.textBaseline = "alphabetic";
    for (let k = 0; k <= 10; k++) {
      if (g.w < 620 && k % 2) continue;
      const v = k / 10; if (v < x0 - 1e-6 || v > x1 + 1e-6) continue;
      c.textAlign = k === 0 ? "left" : k === 10 ? "right" : "center";
      c.fillStyle = muted; c.fillText(`${k * 10}%`, X(v, g), g.h - 5);
    }
    // main course: filled area
    const path = (list) => list.map((d) => [X((d.x0 + d.x1) / 2, g), Y(d[metric] ?? yMin, g)]);
    const main = items.filter((d) => !d.branch), pts = path(main);
    if (pts.length) {
      c.beginPath(); c.moveTo(X(main[0].x0, g), g.plotB); c.lineTo(X(main[0].x0, g), pts[0][1]);
      pts.forEach((p) => c.lineTo(p[0], p[1]));
      const last = main[main.length - 1];
      c.lineTo(X(last.x1, g), pts[pts.length - 1][1]); c.lineTo(X(last.x1, g), g.plotB); c.closePath();
      c.fillStyle = css("--profile-fill"); c.fill();
      c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])));
      c.strokeStyle = line; c.lineWidth = 1.75; c.stroke();
    }
    // alternative branches: dashed, broken wherever the branch ends
    c.setLineDash([4, 3]); c.lineWidth = 1.75; c.strokeStyle = line;
    const br = items.filter((d) => d.branch);
    c.beginPath();
    path(br).forEach((p, i) => (i && br[i].follows === br[i - 1].id ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])));
    c.stroke(); c.setLineDash([]);
    // collision mix
    for (const d of items) {
      const a = X(d.x0, g), b = Math.max(a + 1, X(d.x1, g));
      let y = d.branch ? g.mixTop + 20 : g.mixTop; const hh = d.branch ? 6 : 18;
      for (const [color, share] of d.mix) { c.fillStyle = color; c.fillRect(a, y, b - a - (b - a > 5 ? 0.75 : 0), share * hh + 0.3); y += share * hh; }
    }
    // splits, merges, item boxes
    c.textAlign = "center";
    for (const d of main) {
      const x = X((d.x0 + d.x1) / 2, g);
      if (d.split || d.merge) {
        c.strokeStyle = muted; c.lineWidth = 1; c.beginPath(); c.moveTo(x, PAD.t - 4); c.lineTo(x, g.plotB); c.stroke();
        c.fillStyle = muted; c.fillText(d.split && d.merge ? "Split, merge" : d.split ? "Split" : "Merge", x, 11);
      }
      if (d.items) { c.fillStyle = line; const y = g.plotB - 6; c.fillRect(x - 2.5, y - 2.5, 5, 5); }
    }
  }

  function draw() {
    const dpr = window.devicePixelRatio || 1, g = geom();
    if (!g.w || !g.h) return;
    const W = Math.round(g.w * dpr), H = Math.round(g.h * dpr);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; base = null; }
    if (!base) drawBase(g, dpr);
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, W, H); ctx.drawImage(base, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const mark = (id, color, strong) => {
      const d = byId.get(id); if (!d) return;
      const a = X(d.x0, g), b = Math.max(a + 2, X(d.x1, g)), x = (a + b) / 2, y = Y(d[metric] ?? yMin, g);
      ctx.globalAlpha = strong ? 0.2 : 0.12; ctx.fillStyle = color; ctx.fillRect(a, PAD.t - 6, b - a, g.plotB - PAD.t + 6); ctx.globalAlpha = 1;
      ctx.strokeStyle = color; ctx.lineWidth = strong ? 2 : 1;
      ctx.beginPath(); ctx.moveTo(x, PAD.t - 6); ctx.lineTo(x, g.mixTop + g.mixH); ctx.stroke();
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, strong ? 4.5 : 3.5, 0, 7); ctx.fill();
    };
    if (hov !== sel) mark(hov, css("--ink"), false);
    mark(sel, css("--select"), true);
    if (cursor !== null) {
      const x = X(cursor, g); ctx.fillStyle = css("--ink");
      ctx.fillRect(x - 0.75, PAD.t - 6, 1.5, g.mixTop + g.mixH - PAD.t + 6);
      ctx.beginPath(); ctx.moveTo(x - 5, PAD.t - 12); ctx.lineTo(x + 5, PAD.t - 12); ctx.lineTo(x, PAD.t - 4); ctx.fill();
    }
  }

  function hit(e) {
    const r = canvas.getBoundingClientRect(), g = geom();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const v = x0 + ((clamp(px, PAD.l, g.w - PAD.r - 1) - PAD.l) / (g.w - PAD.l - PAD.r)) * (x1 - x0);
    const at = items.filter((d) => v >= d.x0 && v < d.x1);
    if (!at.length) return -1;
    const main = at.find((d) => !d.branch), br = at.find((d) => d.branch);
    if (!br) return main.id;
    if (!main) return br.id;
    if (py > g.mixTop) return py > g.mixTop + 19 ? br.id : main.id;
    return Math.abs(py - Y(br[metric], g)) < Math.abs(py - Y(main[metric], g)) ? br.id : main.id;
  }
  let down = false, lastSel = -1;
  canvas.addEventListener("pointermove", (e) => {
    const id = hit(e);
    if (down) { if (id >= 0 && id !== lastSel) { lastSel = id; onSelect(id, true); } }
    else if (id !== hov) onHover(id);
  });
  canvas.addEventListener("pointerdown", (e) => { down = true; canvas.setPointerCapture(e.pointerId); lastSel = hit(e); if (lastSel >= 0) onSelect(lastSel, false); });
  canvas.addEventListener("pointerup", () => { down = false; });
  canvas.addEventListener("pointercancel", () => { down = false; });
  canvas.addEventListener("pointerleave", () => { if (!down) onHover(-1); });
  new ResizeObserver(() => draw()).observe(canvas);
  document.fonts?.ready.then(invalidate);

  return {
    setData, setMetric, invalidate, get: (id) => byId.get(id),
    mark(s, h) { if (s === sel && h === hov) return; sel = s; hov = h; draw(); },
    setCursor(v) { cursor = v; draw(); },
  };
}

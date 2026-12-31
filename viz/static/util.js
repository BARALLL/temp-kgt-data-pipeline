export const $ = (sel, root = document) => root.querySelector(sel);
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

export function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || v === "") return "—";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return String(v);
    if (Math.abs(v) !== 0 && Math.abs(v) < 0.001) return v.toExponential(2);
    return Number(v.toFixed(digits)).toString();
  }
  if (Array.isArray(v)) return `[${v.map((x) => fmtNum(x, digits)).join(", ")}]`;
  return String(v);
}
export const fmtInt = (v) => (typeof v === "number" ? Math.round(v).toLocaleString("en-US") : "—");

export function hsl2rgb(h, s, l) {
  h = ((h % 1) + 1) % 1;
  const f = (n) => {
    const k = (n + h * 12) % 12;
    const a = s * Math.min(l, 1 - l);
    return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
  };
  return [f(0), f(8), f(4)];
}
// Lap ramp, 0..1. Deliberately avoids pink, which the UI reserves for the selection.
const RAMP = [[0, "#2f55a4"], [0.25, "#1f8cb0"], [0.5, "#35a56c"], [0.75, "#cdb72b"], [1, "#e0661c"]];
export const RAMP_CSS = `linear-gradient(90deg,${RAMP.map(([t, c]) => `${c} ${t * 100}%`).join(",")})`;
const hexParts = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
// Three.js works in linear light; convert here so 3D colours match the CSS colour key.
const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
export const linear = (rgb) => rgb.map(toLinear);
export const hexLinear = (h) => linear(hexParts(h));
export function ramp(t) {
  t = clamp(Number.isFinite(t) ? t : 0, 0, 1);
  for (let i = 1; i < RAMP.length; i++) {
    if (t <= RAMP[i][0]) {
      const a = (t - RAMP[i - 1][0]) / (RAMP[i][0] - RAMP[i - 1][0]);
      const p = hexParts(RAMP[i - 1][1]), q = hexParts(RAMP[i][1]);
      return linear(p.map((v, k) => v + (q[k] - v) * a));
    }
  }
  return hexLinear(RAMP[RAMP.length - 1][1]);
}

// KCL base types coloured by what they do to a kart, so families read together:
// road = greys, off-road = greens (darker is slower), boost = oranges, ramps = yellows,
// water = blue, walls = slate blues, falls = reds, triggers and other invisible types = violets.
export const COLLISION_COLORS = [
  "#87929a", "#a9b8c0", "#a8b86a", "#7f9c3f", "#55752c", "#b9cdd6", "#f07c1d", "#f5a02a",
  "#e8c22e", "#6f7b83", "#c2392b", "#2f86c9", "#6d86a8", "#93a9c6", "#7f8fc0", "#567096",
  "#8f2a22", "#8a63c9", "#a48ad6", "#d9a91f", "#7a90ae", "#5e8f8b", "#4f9a94", "#98a3a9",
  "#b7a3e0", "#a3b5cc", "#9477cf", "#c0b0e6", "#b0bfd4", "#77a5a0", "#48618a", "#8197bb",
];

export const prettyName = (s) => String(s ?? "").replace(/_+/g, " ").trim();

export async function fetchJson(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error || msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}

const DTYPE_CTORS = {
  f4: Float32Array, f8: Float64Array, ...(globalThis.Float16Array ? { f2: globalThis.Float16Array } : {}),
  u1: Uint8Array, u2: Uint16Array, u4: Uint32Array, u8: BigUint64Array,
  i1: Int8Array, i2: Int16Array, i4: Int32Array, i8: BigInt64Array,
  b1: Int8Array,
};

// Parse the server's KGT1 binary bundle: magic | u32 header len | JSON header | raw sections.
export async function fetchBundle(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${url}`);
  const buf = await r.arrayBuffer();
  const dv = new DataView(buf);
  const magic = String.fromCharCode(...new Uint8Array(buf, 0, 4));
  if (magic !== "KGT1") throw new Error(`bad bundle magic ${magic} for ${url}`);
  const hlen = dv.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hlen)));
  let offset = 8 + hlen;
  const sections = {};
  for (const sec of header.sections) {
    const bytes = buf.slice(offset, offset + sec.nbytes);
    const type = sec.dtype.replace(/^[<>|=]/, "");
    const Ctor = DTYPE_CTORS[type];
    if (!Ctor) throw new Error(`unsupported dtype ${sec.dtype}`);
    const arr = new Ctor(bytes);
    sections[sec.name] = { data: arr, shape: sec.shape, dtype: sec.dtype };
    offset += sec.nbytes;
  }
  return { header, sections, bytes: buf.byteLength };
}

export function vecDist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}
export function triArea(a, b, c) {
  const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
  const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
  const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
  return 0.5 * Math.hypot(cx, cy, cz);
}

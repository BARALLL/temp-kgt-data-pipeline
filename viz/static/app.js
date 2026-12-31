import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";
import { $, esc, fmtNum, fmtInt, clamp, ramp, RAMP_CSS, hsl2rgb, linear, hexLinear, COLLISION_COLORS, prettyName, fetchJson, fetchBundle, vecDist, triArea } from "./util.js";
import { POINTS_VERTEX, POINTS_FRAGMENT, PICK_FRAGMENT, pointUniforms } from "./shaders.js";
import { createProfile } from "./profile.js";

/* ============================================================
   State
============================================================ */
const state = {
  datasets: [],
  entry: null,            // current dataset registry entry
  detail: null,           // /api/detail payload
  mesh: null,             // {header, sections, triToSegment, sourceToTriRow, baseColors}
  points: null,           // {header, sections, segmentCounts, segmentOffsets, progressByRow, subIndices, stride}
  checkpoints: null,      // /api/checkpoints
  steps: null,
  stage: null,            // open pipeline stage id, null = whole result
  configSchema: null,
  configDraft: null,
  currentConfig: null,
  selected: null,         // {type:'node'|'edge'|'point'|'checkpoint'|'startpoint'|'triangle', ...}
  hover: null,
  highlightCollision: -1,
  diff: null,
  loadSeq: 0,
  cache: new Map(),       // dataset_id -> loaded payloads (small LRU)
  segmentFullCache: new Map(),
  tour: null,             // {curve, t, last, xs}
  jobTimer: null,
  legendTab: "points",
};
const DEFAULT_LAYERS = { mesh: true, points: true, graph: true, edges: true, checkpoints: false, routes: false, cuts: false, frames: false };
const layers = { ...DEFAULT_LAYERS, grid: true };

const nodeById = new Map();       // node_id -> record
const segById = new Map();        // segment_id -> segments_light record
const segRowById = new Map();     // segment_id -> row in points arrays
const nodePos = new Map();        // node_id -> [x,y,z]
const incoming = new Map(), outgoing = new Map(); // node_id -> edge records
let sortedNodes = [], forwardEdges = [], mainNodes = [];

const store = {
  get(k) { try { return localStorage.getItem(`kgt.${k}`); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(`kgt.${k}`, v); } catch { /* private mode */ } },
};
const icon = (name) => `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;

/* ============================================================
   Feedback: activity log, notices, job status
============================================================ */
function log(msg, cls = "") {
  const box = $("#logBox");
  const div = document.createElement("div");
  if (cls) div.className = cls;
  div.innerHTML = `<time>${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false })}</time><span>${esc(msg)}</span>`;
  box.prepend(div);
  while (box.children.length > 220) box.lastChild.remove();
  if (cls === "err") notice(msg, true);
}
function notice(msg, isError = false) {
  const el = document.createElement("div");
  el.className = `notice${isError ? " err" : ""}`;
  el.innerHTML = `<span>${esc(msg)}</span><button aria-label="Dismiss">${icon("close")}</button>`;
  el.querySelector("button").addEventListener("click", () => el.remove());
  $("#notices").append(el);
  while ($("#notices").children.length > 4) $("#notices").children[1].remove();
  if (!isError) setTimeout(() => el.remove(), 5000);
}
function setJobStatus(text, detail = "") {
  const el = $("#jobStatus");
  el.hidden = !text;
  el.innerHTML = text ? `<span>${esc(text)}</span><small>${esc(detail)}</small>` : "";
}
function showLoading(text) { $("#loading").hidden = false; $("#loadingText").textContent = text; }
function hideLoading() { $("#loading").hidden = true; }

/* ============================================================
   Three.js scene
============================================================ */
const THEMES = {
  light: { bg: 0xdfe6e8, grid: 0xb3c0c5, gridMain: 0x9fafb5, wire: 0x16262e, link: "#1f4d63", reverse: "#8397a1", split: "#7a4be0", merge: "#4b62d8", cut: 0x16262e, hover: 0x16262e, select: 0xcf0a68 },
  dark: { bg: 0x1c272d, grid: 0x2f3f48, gridMain: 0x3d505a, wire: 0xe8eff1, link: "#9fd0e6", reverse: "#5d727d", split: "#b797ff", merge: "#93a8ff", cut: 0xe8eff1, hover: 0xffffff, select: 0xff6bb0 },
};
let theme = THEMES[document.documentElement.dataset.theme] || THEMES.light;
const selectRGB = () => hexLinear(`#${theme.select.toString(16).padStart(6, "0")}`);

const wrap = $("#canvasWrap");
const scene = new THREE.Scene();
scene.background = new THREE.Color(theme.bg);
scene.fog = new THREE.Fog(theme.bg, 2500, 9000);

const camera = new THREE.PerspectiveCamera(55, 1, 0.5, 20000);
camera.position.set(420, 380, 620);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
wrap.appendChild(renderer.domElement);
renderer.domElement.style.cursor = "grab";


const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.screenSpacePanning = true;
controls.maxDistance = 9000;
controls.minDistance = 2;


scene.add(new THREE.HemisphereLight(0xffffff, 0xaab4ba, 1.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(600, 900, 300);
scene.add(sun);

let grid = null;
function buildGrid() {
  const old = grid;
  grid = new THREE.GridHelper(2000, 40, theme.gridMain, theme.grid);
  grid.material.transparent = true; grid.material.opacity = 0.35; grid.position.y = -60;
  if (old) { grid.scale.copy(old.scale); grid.position.copy(old.position); grid.visible = old.visible; scene.remove(old); old.geometry.dispose(); old.material.dispose(); }
  scene.add(grid);
}
buildGrid();


const trackGroup = new THREE.Group(); scene.add(trackGroup);
const pickScene = new THREE.Scene();
let pickRT = null;
const pickPixel = new Uint8Array(4);

// markers that live outside the per-track group
const hoverMarker = new THREE.Mesh(
  new THREE.RingGeometry(0.86, 1, 48),
  new THREE.MeshBasicMaterial({ color: theme.hover, transparent: true, opacity: 0.95, depthTest: false }));
hoverMarker.renderOrder = 30; hoverMarker.visible = false; scene.add(hoverMarker);

const selMarker = new THREE.Mesh(
  new THREE.RingGeometry(0.88, 1, 48),
  new THREE.MeshBasicMaterial({ color: theme.select, transparent: true, opacity: 0.95, depthTest: false }));
selMarker.renderOrder = 31; selMarker.visible = false; scene.add(selMarker);

const pointMarker = new THREE.Mesh(
  new THREE.SphereGeometry(1, 16, 12),
  new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.95, depthTest: false }));
pointMarker.renderOrder = 32; pointMarker.visible = false; scene.add(pointMarker);

const selFrames = new THREE.Group(); scene.add(selFrames);

// handle to per-track three objects
const T = {
  mesh: null, meshWire: null, points: null, pickPoints: null, pointsMat: null, pickMat: null,
  nodesMesh: null, edgesMesh: null, arrowsMesh: null,
  cpGroup: null, cpMarkers: null, cpLines: null, startMesh: null, routesGroup: null,
  cutsGroup: null, framesGroup: null, diffGroup: null,
  detailedCuts: null, bounds: null, radius: 800, center: new THREE.Vector3(),
};

function setPickSize() {
  if (!pickRT) return;
  const size = new THREE.Vector2();
  renderer.getDrawingBufferSize(size);
  pickRT.setSize(Math.max(1, size.x), Math.max(1, size.y));
}
function resize() {
  const w = wrap.clientWidth || 2, h = wrap.clientHeight || 2;
  camera.aspect = w / h;
  // centre the course in the space beside the colour key, not under it
  if (w > 640) camera.setViewOffset(w, h, -Math.min(110, w * 0.12), 0, w, h); else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  const ps = renderer.getPixelRatio();
  for (const m of [T.pointsMat, T.pickMat]) if (m) m.uniforms.uPixelScale.value = ps;
  setPickSize();
}
window.addEventListener("resize", resize);

new ResizeObserver(resize).observe(wrap);

function setTheme(name) {
  document.documentElement.dataset.theme = name; store.set("theme", name);
  theme = THEMES[name];
  scene.background.set(theme.bg); scene.fog.color.set(theme.bg);
  hoverMarker.material.color.set(theme.hover); selMarker.material.color.set(theme.select);
  if (T.meshWire) T.meshWire.material.color.set(theme.wire);
  T.cutsGroup?.traverse((o) => o.material?.color.set(theme.cut));
  buildGrid(); profile.invalidate();
  if (state.detail) applyAllHighlights();
}

/* ---------- camera flight ---------- */
let camTween = null;
function flyTo(targetPos, dist, durMs = 750) {
  const t = new THREE.Vector3(...targetPos);
  const dir = camera.position.clone().sub(controls.target);
  if (dir.lengthSq() < 1e-6) dir.set(1, 0.6, 1);
  dir.normalize();
  const toPos = t.clone().add(dir.multiplyScalar(Math.max(8, dist)));
  camTween = {
    t0: performance.now(), dur: durMs,
    fromPos: camera.position.clone(), toPos,
    fromTg: controls.target.clone(), toTg: t,
  };
}

function flyToNode(nodeId) {
  const pos = nodePos.get(nodeId); if (!pos) return;
  const node = nodeById.get(nodeId);
  const w = node?.features?.quad_width || node?.frame?.segment_length_m || 60;
  flyTo(pos, clamp(w * 4, 170, 900), 700);
}
function resetView(top = false, instant = false) {
  stopTour();
  const c = T.center, r = T.radius;
  const fit = r * 1.6 / Math.min(1, Math.max(0.5, camera.aspect * 0.8));
  const dir = top ? new THREE.Vector3(0, 1, 0.0001) : new THREE.Vector3(0.62, 0.62, 0.62).normalize();
  const toPos = c.clone().add(dir.multiplyScalar(fit));
  if (instant) { camera.position.copy(toPos); controls.target.copy(c); camTween = null; return; }
  camTween = { t0: performance.now(), dur: 700, fromPos: camera.position.clone(), toPos, fromTg: controls.target.clone(), toTg: c.clone() };
}
controls.addEventListener("start", () => { camTween = null; stopTour(); });

function easeInOut(x) { return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2; }

/* ---------- fly the lap: chase camera along the main course ---------- */
function startTour() {
  const list = mainNodes.filter((n) => nodePos.has(n.node_id));
  if (list.length < 4) return;
  if (controls.autoRotate) toggleAutoRotate();
  const pts = list.map((n) => new THREE.Vector3(...nodePos.get(n.node_id)));
  const gaps = pts.slice(1).map((p, i) => p.distanceTo(pts[i])).sort((a, b) => a - b);
  const closed = pts[0].distanceTo(pts[pts.length - 1]) < 4 * gaps[gaps.length >> 1];
  const curve = new THREE.CatmullRomCurve3(pts, closed, "centripetal");
  curve.arcLengthDivisions = pts.length * 12;
  // start from the selected node if there is one
  const at = state.selected?.type === "node" ? list.findIndex((n) => n.node_id === state.selected.node_id) : -1;
  const segsN = closed ? pts.length : pts.length - 1;
  let u = 0;
  if (at > 0) { const L = curve.getLengths(); u = L[Math.round((at / segsN) * (L.length - 1))] / L[L.length - 1]; }
  state.tour = { curve, closed, list, segsN, u, len: curve.getLength(), last: performance.now(), blend: 0 };
  camTween = null;
  clearSelection(); setHover(null);
  $("#btnTour").innerHTML = `${icon("stop")}<span>Stop</span>`;
}
function stopTour() {
  if (!state.tour) return;
  state.tour = null; profile.setCursor(null); updateReadout();
  $("#btnTour").innerHTML = `${icon("play")}<span>Fly the lap</span>`;
}
function stepTour(now) {
  const tr = state.tour; if (!tr) return;
  const dt = Math.min(0.1, (now - tr.last) / 1000); tr.last = now;
  const speed = clamp(tr.len / 45, 25, 160);           // about 45 s a lap
  tr.u += (speed * dt) / tr.len;
  if (tr.u >= 1) { if (!tr.closed) { stopTour(); return; } tr.u -= 1; }
  const wrapU = (u) => (tr.closed ? ((u % 1) + 1) % 1 : clamp(u, 0, 1));
  const ahead = tr.curve.getPointAt(wrapU(tr.u + 45 / tr.len));
  const eye = tr.curve.getPointAt(wrapU(tr.u - 70 / tr.len)); eye.y += 38;
  tr.blend = Math.min(1, tr.blend + dt / 1.2);
  const k = tr.blend < 1 ? 1 - Math.pow(0.02, dt * (0.5 + 2 * tr.blend)) : 1 - Math.pow(0.0005, dt);
  camera.position.lerp(eye, k); controls.target.lerp(ahead, k);
  const f = tr.curve.getUtoTmapping(tr.u) * tr.segsN;
  const i = Math.floor(f) % tr.list.length, it = profile.get(tr.list[i].node_id);
  if (it) {
    const x = clamp(it.x0 + (it.x1 - it.x0) * (f % 1 + 0.5), 0, 1);
    profile.setCursor(x);
    $("#profileReadout").textContent = readoutFor(tr.list[i].node_id);
  }
}

/* ============================================================
   Animation loop
============================================================ */
const clock = new THREE.Clock();
let fpsFrames = 0, hudTimer = 0;
let pointerDirty = false, lastHoverAt = 0;
const pointerNDC = new THREE.Vector2(-2, -2);
let pointerClient = { x: 0, y: 0 };
let pointerDownPos = null, pointerDownAt = 0, dragging = false;

const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const t = clock.getElapsedTime();

  if (camTween) {
    const k = clamp((now - camTween.t0) / camTween.dur, 0, 1);
    const e = easeInOut(k);
    camera.position.lerpVectors(camTween.fromPos, camTween.toPos, e);
    controls.target.lerpVectors(camTween.fromTg, camTween.toTg, e);
    if (k >= 1) camTween = null;
  }
  stepTour(now);
  controls.update();

  selMarker.quaternion.copy(camera.quaternion); hoverMarker.quaternion.copy(camera.quaternion);
  // pulsing / distance-scaled markers
  const pulse = 1 + 0.06 * (calm ? 0 : Math.sin(t * 3.2));
  if (selMarker.visible) selMarker.scale.setScalar(selMarker.userData.r * pulse);
  if (hoverMarker.visible) hoverMarker.scale.setScalar(hoverMarker.userData.r * (2 - pulse) * 0.9);
  if (pointMarker.visible) pointMarker.scale.setScalar(clamp(camera.position.distanceTo(pointMarker.position) * 0.008, 0.4, 14));


  // throttled hover picking (skip while orbiting or flying)
  if (pointerDirty && !dragging && !state.tour && now - lastHoverAt > 34) {
    lastHoverAt = now; pointerDirty = false;
    updateHover(false);
  }

  fpsFrames++;
  if (now - hudTimer > 500) {
    const fps = Math.round(fpsFrames * 1000 / Math.max(1, now - hudTimer));
    fpsFrames = 0; hudTimer = now;
    const el = $("#hud"), cp = camera.position;
    if (!el.hidden) el.textContent = `${fps} fps, camera ${fmtNum(cp.x, 0)}, ${fmtNum(cp.y, 0)}, ${fmtNum(cp.z, 0)}`;
  }
  renderer.render(scene, camera);
}

/* ============================================================
   API + track loading
============================================================ */
const api = (path, datasetId) => `/api/${path}?dataset=${encodeURIComponent(datasetId)}`;

async function fetchTracks() {
  const data = await fetchJson("/api/tracks");
  state.datasets = data.tracks || [];
  renderTrackList();
  return state.datasets;
}

async function loadTrack(datasetId, opts = {}) {
  const entry = state.datasets.find((d) => d.dataset_id === datasetId);
  if (!entry) { log(`There is no dataset called ${datasetId}`, "err"); return; }
  const seq = ++state.loadSeq;
  showLoading(`Loading ${prettyName(entry.track)}, ${fmtInt(entry.summary?.points)} points`);
  try {
    let payload = state.cache.get(datasetId);
    if (!payload) {
      const [detail, meshBundle, pointsBundle, checkpoints, steps, configSchema] = await Promise.all([
        fetchJson(api("detail", datasetId)),
        fetchBundle(api("mesh.bin", datasetId)),
        fetchBundle(api("points.bin", datasetId)),
        fetchJson(api("checkpoints", datasetId)),
        fetchJson(api("steps", datasetId)),
        fetchJson(api("config", datasetId)),
      ]);
      if (seq !== state.loadSeq) return;
      payload = { entry, detail, meshBundle, pointsBundle, checkpoints, steps, configSchema, diff: opts.diff || null };
      prepareDerived(payload);
      state.cache.set(datasetId, payload);
      while (state.cache.size > 3) {
        const oldest = state.cache.keys().next().value;
        if (oldest === datasetId) break;
        state.cache.delete(oldest);
      }
    } else {
      state.cache.delete(datasetId); state.cache.set(datasetId, payload); // touch LRU
      if (opts.diff) payload.diff = opts.diff;
    }
    // same course (a recompute or its original): hold the camera so the two can be compared
    const sameCourse = state.entry?.track === entry.track;
    const first = !state.entry;
    stopTour();
    state.selected = null; state.hover = null; $("#hoverCard").hidden = true;
    state.entry = entry; state.detail = payload.detail;
    state.checkpoints = payload.checkpoints; state.steps = payload.steps;
    state.configSchema = payload.configSchema;
    state.currentConfig = { ...payload.configSchema.defaults, ...(payload.detail.summary?.config || payload.configSchema.current || {}) };
    state.diff = payload.diff || null;
    if (entry.source === "recompute" && !state.diff) {
      fetchDiffFor(entry).then((d) => { if (d && state.entry === entry) { state.diff = d; renderDiffPanel(); buildDiffGroup(); layoutNodes(); } });
    }
    buildTrackScene(payload);
    if (!sameCourse) resetView(false, first);
    renderTitle(); renderTrackList();
    document.title = `${prettyName(entry.track)} | KGT Viz`;
    history.replaceState(null, "", `#${encodeURIComponent(datasetId)}`);
    renderStages();
    buildConfigPanel();
    renderLegend();
    buildProfileData(payload);
    renderInspector();
    renderDiffPanel();
    if (entry.source !== "recompute" && $("#tab-compare").getAttribute("aria-selected") === "true") showTab("inspect");
    hideLoading();
    log(`Loaded ${prettyName(entry.track)}: ${payload.detail.nodes.length} nodes, ${payload.detail.edges.length} links, ${((payload.pointsBundle.bytes + payload.meshBundle.bytes) / 1048576).toFixed(1)} MB`, "ok");
  } catch (err) {
    if (seq !== state.loadSeq) return;
    console.error(err);
    hideLoading();
    log(`Could not load ${prettyName(entry.track)}: ${err.message}`, "err");
  }
}

async function fetchDiffFor(entry) {
  try {
    const d = await fetchJson(api("diff", entry.dataset_id));
    if (state.cache.has(entry.dataset_id)) state.cache.get(entry.dataset_id).diff = d;
    return d;
  } catch { return null; }
}

function prepareDerived(payload) {
  const { detail, meshBundle, pointsBundle } = payload;
  // segment row counts / offsets in the flat (segment-major) point arrays
  const segArr = pointsBundle.sections.segment.data;
  const S = pointsBundle.header.segments;
  const counts = new Uint32Array(S);
  for (let i = 0; i < segArr.length; i++) counts[segArr[i]]++;
  const offsets = new Uint32Array(S + 1);
  for (let i = 0; i < S; i++) offsets[i + 1] = offsets[i] + counts[i];
  // mesh triangle -> segment (first sampled point sourcing that triangle wins)
  const srcArr = pointsBundle.sections.source_triangle.data;
  const meshSrc = meshBundle.sections.source_index.data;
  let maxSrc = -1;
  for (let i = 0; i < meshSrc.length; i++) if (meshSrc[i] > maxSrc) maxSrc = meshSrc[i];
  const triToSegment = new Int32Array(Math.max(0, maxSrc + 1)).fill(-1);
  const n = Math.min(srcArr.length, segArr.length);
  for (let i = 0; i < n; i++) {
    const s = srcArr[i];
    if (s >= 0 && s <= maxSrc && triToSegment[s] < 0) triToSegment[s] = segArr[i];
  }
  const sourceToTriRow = new Map();
  for (let i = 0; i < meshSrc.length; i++) if (!sourceToTriRow.has(meshSrc[i])) sourceToTriRow.set(meshSrc[i], i);
  // per-row race progress (for point colouring)
  const progressByRow = new Float32Array(S);
  const segIds = detail.frames?.segment_ids || [];
  const rowBySegId = new Map(segIds.map((id, i) => [id, i]));
  for (const node of detail.nodes || []) {
    const row = rowBySegId.get(node.segment_id);
    if (row !== undefined) progressByRow[row] = node.features?.progress ?? node.progress_by_route?.["0"] ?? 0;
  }
  // collision-type counts per segment row, for the lap profile
  const collArr = pointsBundle.sections.collision.data;
  const mix = new Uint32Array(S * 32);
  for (let i = 0; i < segArr.length; i++) mix[segArr[i] * 32 + (collArr[i] & 31)]++;
  payload.derived = { mix, segmentCounts: counts, segmentOffsets: offsets, triToSegment, sourceToTriRow, progressByRow, rowBySegId };
}

function buildIndexes(detail) {
  nodeById.clear(); segById.clear(); segRowById.clear(); nodePos.clear();
  incoming.clear(); outgoing.clear();
  sortedNodes = [...(detail.nodes || [])].sort((a, b) => (a.node_id ?? 0) - (b.node_id ?? 0));
  forwardEdges = (detail.edges || []).filter((e) => !e.is_reverse);
  const segIds = detail.frames?.segment_ids || [];
  segIds.forEach((id, i) => segRowById.set(id, i));
  for (const s of detail.segments || []) segById.set(s.segment_id, s);
  for (const node of sortedNodes) {
    nodeById.set(node.node_id, node);
    incoming.set(node.node_id, []); outgoing.set(node.node_id, []);
    let pos = node.centroid_world;
    if (!pos) {
      const row = segRowById.get(node.segment_id);
      pos = detail.frames?.segment_centroids?.[row];
    }
    if (pos) nodePos.set(node.node_id, pos);
  }
  for (const e of detail.edges || []) {
    if (outgoing.has(e.source)) outgoing.get(e.source).push(e);
    if (incoming.has(e.target)) incoming.get(e.target).push(e);
  }
}

/* ---------- disposal ---------- */
function disposeDeep(root) {
  const geos = new Set(), mats = new Set();
  root.traverse((o) => {
    if (o.geometry) geos.add(o.geometry);
    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => mats.add(m));
  });
  geos.forEach((g) => g.dispose());
  mats.forEach((m) => m.dispose());
  while (root.children.length) root.remove(root.children[0]);
}

function clearTrackScene() {
  for (const k of ["mesh", "meshWire", "points", "pickPoints", "nodesMesh", "edgesMesh", "arrowsMesh",
                   "cpGroup", "cpMarkers", "cpLines", "startMesh", "routesGroup", "cutsGroup", "framesGroup", "diffGroup", "detailedCuts"]) T[k] = null;
  T.pointsMat = T.pickMat = null;
  disposeDeep(trackGroup);
  disposeDeep(pickScene);
  disposeDeep(selFrames);
  state.mesh = null; state.points = null;
  hoverMarker.visible = false; selMarker.visible = false; pointMarker.visible = false;
}

/* ============================================================
   Scene builders
============================================================ */

const collisionRGB = (code) => hexLinear(COLLISION_COLORS[clamp(code | 0, 0, 31)]);


function buildTrackScene(payload) {
  clearTrackScene();
  buildIndexes(payload.detail);
  { // bounds first so node/edge radii can auto-scale to this track
    const pb0 = payload.pointsBundle.header.bounds;
    const mn0 = [...pb0.min], mx0 = [...pb0.max];
    T.bounds = { min: mn0, max: mx0 };
    T.center = new THREE.Vector3((mn0[0] + mx0[0]) / 2, (mn0[1] + mx0[1]) / 2, (mn0[2] + mx0[2]) / 2);
    T.radius = Math.max(30, 0.5 * Math.hypot(mx0[0] - mn0[0], mx0[1] - mn0[1], mx0[2] - mn0[2]));
    const nEl = $("#nodeRadius"), eEl = $("#edgeRadius");
    if (nEl) { nEl.value = clamp(T.radius * 0.0062, 2, 10); $("#nodeRadiusOut").textContent = `${parseFloat(nEl.value).toFixed(1)} m`; }
    if (eEl) { eEl.value = clamp(T.radius * 0.0022, 0.6, 3.2); $("#edgeRadiusOut").textContent = `${parseFloat(eEl.value).toFixed(1)} m`; }
  }
  buildMesh(payload);
  buildPoints(payload);
  buildGraph(payload.detail);
  buildCheckpoints(payload);
  buildFramesAll(payload.detail);
  buildCutsAll(payload.detail);
  buildDiffGroup();
  grid.scale.setScalar((T.radius * 2.8) / 2000);
  grid.position.y = T.bounds.min[1] - 2;
  scene.fog.near = T.radius * 3.2; scene.fog.far = T.radius * 10;
  applyLayers();
  applyUiToScene(false);
  resize();
}

function buildMesh(payload) {
  const { header, sections } = payload.meshBundle;
  const pos = sections.positions.data;           // (T*3,3) float32
  const triCount = header.triangles;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const colors = new Float32Array(pos.length);
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  const mat = new THREE.MeshLambertMaterial({
    vertexColors: true, flatShading: true, side: THREE.DoubleSide,
    transparent: true, opacity: 0.85,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.userData.pick = "mesh"; mesh.frustumCulled = false; mesh.renderOrder = 1;
  const wire = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ wireframe: true, color: theme.wire, transparent: true, opacity: 0.22 }));
  wire.frustumCulled = false; wire.renderOrder = 2; wire.visible = false;
  trackGroup.add(mesh, wire);
  T.mesh = mesh; T.meshWire = wire;
  state.mesh = {
    header, sections, triCount,
    triToSegment: payload.derived.triToSegment,
    sourceToTriRow: payload.derived.sourceToTriRow,
    baseColors: new Float32Array(colors.length),
  };
  updateMeshBaseColors();
}

function updateMeshBaseColors() {
  if (!state.mesh) return;
  const mode = $("#meshColorMode")?.value || "collision";
  const { sections, header, triCount, baseColors } = state.mesh;
  const pos = sections.positions.data;
  const yMin = header.bounds.min[1], ySpan = Math.max(1, header.bounds.max[1] - header.bounds.min[1]);
  for (let i = 0; i < triCount; i++) {
    let rgb;
    if (mode === "height") {
      const y = (pos[i * 9 + 1] + pos[i * 9 + 4] + pos[i * 9 + 7]) / 3;
      rgb = ramp((y - yMin) / ySpan);
    } else rgb = collisionRGB(sections.collision.data[i]);
    for (let v = 0; v < 3; v++) {
      const o = (i * 3 + v) * 3;
      baseColors[o] = rgb[0]; baseColors[o + 1] = rgb[1]; baseColors[o + 2] = rgb[2];
    }
  }
  updateMeshColors();
}

function updateMeshColors() {
  if (!T.mesh || !state.mesh) return;
  const { sections, triCount, baseColors, triToSegment } = state.mesh;
  const attr = T.mesh.geometry.attributes.color, out = attr.array;
  const selSegRow = selectedSegmentRow(), pink = selectRGB();
  const src = sections.source_index.data, coll = sections.collision.data;
  const bg = new THREE.Color(theme.bg), back = [bg.r, bg.g, bg.b];
  for (let i = 0; i < triCount; i++) {
    let mixTo = null, a = 0;
    if (state.highlightCollision >= 0 && coll[i] !== state.highlightCollision) { mixTo = back; a = 0.8; }
    else if (selSegRow >= 0) {
      if (triToSegment[src[i]] === selSegRow) { if (!layers.cuts) { mixTo = pink; a = 0.35; } } else { mixTo = back; a = 0.45; }
    }
    for (let k = 0; k < 9; k++) {
      const o = i * 9 + k;
      out[o] = mixTo ? baseColors[o] + (mixTo[k % 3] - baseColors[o]) * a : baseColors[o];
    }
  }
  attr.needsUpdate = true;
}


function pointsStride() { return parseInt($("#pointStride")?.value || "1", 10) || 1; }

function buildPoints(payload) {
  if (T.points) { trackGroup.remove(T.points); }
  if (T.pickPoints) { pickScene.remove(T.pickPoints); }
  if (T.points && T.points.geometry) T.points.geometry.dispose();
  if (T.pointsMat) T.pointsMat.dispose();
  if (T.pickMat) T.pickMat.dispose();
  const stride = pointsStride();
  const { header, sections } = payload.pointsBundle;
  const world = sections.world.data;               // flat (N,3)
  const seg = sections.segment.data;               // (N,) row ids
  const idxSeg = sections.index_in_segment.data;
  const coll = sections.collision.data;
  const N = header.count;
  const subCount = Math.ceil(N / stride);
  const subIndices = new Uint32Array(subCount);
  const posArr = new Float32Array(subCount * 3);
  const colArr = new Float32Array(subCount * 3);
  const segArr = new Float32Array(subCount);
  const collArr = new Float32Array(subCount);
  const progArr = new Float32Array(subCount);
  const idxArr = new Float32Array(subCount);
  const progressByRow = payload.derived.progressByRow;
  let w = 0;
  for (let i = 0; i < N; i += stride) {
    subIndices[w] = i;
    posArr[w * 3] = world[i * 3]; posArr[w * 3 + 1] = world[i * 3 + 1]; posArr[w * 3 + 2] = world[i * 3 + 2];
    segArr[w] = seg[i]; collArr[w] = coll[i]; progArr[w] = progressByRow[seg[i]] || 0; idxArr[w] = i;
    w++;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
  geo.setAttribute("aColor", new THREE.BufferAttribute(colArr, 3));
  geo.setAttribute("aSegment", new THREE.BufferAttribute(segArr, 1));
  geo.setAttribute("aCollision", new THREE.BufferAttribute(collArr, 1));
  geo.setAttribute("aProgress", new THREE.BufferAttribute(progArr, 1));
  geo.setAttribute("aIndex", new THREE.BufferAttribute(idxArr, 1));

  const dispUniforms = pointUniforms();
  const pointsMat = new THREE.ShaderMaterial({
    uniforms: dispUniforms, vertexShader: POINTS_VERTEX, fragmentShader: POINTS_FRAGMENT,
    transparent: true, depthWrite: false, depthTest: true,
  });
  const pickUniforms = pointUniforms();
  const pickMat = new THREE.ShaderMaterial({
    uniforms: pickUniforms, vertexShader: POINTS_VERTEX, fragmentShader: PICK_FRAGMENT,
    transparent: false, depthWrite: true, depthTest: true,
  });
  const points = new THREE.Points(geo, pointsMat);
  points.frustumCulled = false; points.renderOrder = 5; points.userData.pick = "points";
  const pickPoints = new THREE.Points(geo, pickMat);
  pickPoints.frustumCulled = false; pickPoints.renderOrder = 5;
  trackGroup.add(points); pickScene.add(pickPoints);
  T.points = points; T.pickPoints = pickPoints; T.pointsMat = pointsMat; T.pickMat = pickMat;
  state.points = {
    header, sections, N, stride, subIndices,
    segmentCounts: payload.derived.segmentCounts,
    segmentOffsets: payload.derived.segmentOffsets,
    progressByRow,
  };
  updatePointColors();
  syncPointUniforms();
}

function updatePointColors() {
  if (!T.points || !state.points) return;
  const mode = $("#pointColorMode")?.value || "collision";
  const { sections, subIndices, header } = state.points;
  const coll = sections.collision.data, src = sections.source_triangle.data, world = sections.world.data;
  const prog = T.points.geometry.attributes.aProgress.array;
  const out = T.points.geometry.attributes.aColor.array;
  const yMin = header.bounds.min[1], ySpan = Math.max(1, header.bounds.max[1] - header.bounds.min[1]);
  for (let w = 0; w < subIndices.length; w++) {
    const i = subIndices[w];
    let rgb;
    if (mode === "progress") rgb = ramp(prog[w]);
    else if (mode === "height") rgb = ramp((world[i * 3 + 1] - yMin) / ySpan);
    else if (mode === "source") rgb = linear(hsl2rgb(((src[i] * 0.6180339887) % 1 + 1) % 1, 0.55, 0.52));
    else rgb = collisionRGB(coll[i]);
    out[w * 3] = rgb[0]; out[w * 3 + 1] = rgb[1]; out[w * 3 + 2] = rgb[2];
  }
  T.points.geometry.attributes.aColor.needsUpdate = true;
}

function syncPointUniforms() {
  if (!T.pointsMat) return;
  const op = parseFloat($("#pointOpacity")?.value || "0.9");
  const sz = parseFloat($("#pointSize")?.value || "12");
  for (const m of [T.pointsMat, T.pickMat]) {
    if (!m) continue;
    m.uniforms.uOpacity.value = op;
    m.uniforms.uSize.value = sz;
    m.uniforms.uPixelScale.value = renderer.getPixelRatio();
    m.uniforms.uHighlightCollision.value = state.highlightCollision;
  }
  applySegmentDimUniforms();
}

function buildGraph(detail) {
  const nodes = sortedNodes;
  const nodeGeo = new THREE.SphereGeometry(1, 18, 12);
  const xray = !!$("#graphXray")?.checked;
  const nodeMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.97, depthTest: !xray });
  const nodesMesh = new THREE.InstancedMesh(nodeGeo, nodeMat, Math.max(1, nodes.length));
  nodesMesh.userData.pick = "node"; nodesMesh.frustumCulled = false; nodesMesh.renderOrder = 8;
  nodes.forEach((n, i) => nodesMesh.setColorAt(i, new THREE.Color(1, 1, 1)));

  const edgeCount = Math.max(1, detail.edges.length);
  const edgeGeo = new THREE.CylinderGeometry(1, 1, 1, 10, 1, false);
  const edgeMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9, depthTest: !xray });
  const edgesMesh = new THREE.InstancedMesh(edgeGeo, edgeMat, edgeCount);
  edgesMesh.userData.pick = "edge"; edgesMesh.frustumCulled = false; edgesMesh.renderOrder = 7;
  detail.edges.forEach((e, i) => edgesMesh.setColorAt(i, new THREE.Color(1, 1, 1)));

  const arrowGeo = new THREE.ConeGeometry(1, 3, 12);
  const arrowMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.95, depthTest: !xray });
  const arrowsMesh = new THREE.InstancedMesh(arrowGeo, arrowMat, Math.max(1, forwardEdges.length));
  arrowsMesh.userData.pick = "edge"; arrowsMesh.userData.forwardEdges = forwardEdges;
  arrowsMesh.frustumCulled = false; arrowsMesh.renderOrder = 8;
  forwardEdges.forEach((e, i) => arrowsMesh.setColorAt(i, new THREE.Color(1, 1, 1)));

  trackGroup.add(nodesMesh, edgesMesh, arrowsMesh);
  T.nodesMesh = nodesMesh; T.edgesMesh = edgesMesh; T.arrowsMesh = arrowsMesh;
  layoutNodes(); layoutEdges();
}

function buildCheckpoints(payload) {
  const data = payload.checkpoints;
  const group = new THREE.Group(); group.userData.pickGroup = true;
  const cps = data.checkpoints || [];
  const lift = clamp((T.radius || 800) * 0.006, 2, 9);
  const centerByIndex = new Map();
  const gatePos = [], gateCol = [];
  const colFor = (cp) => cp.type === "lap_counter" ? hexLinear("#e8a31c") : (cp.type === "key_checkpoint" ? hexLinear("#7a4be0") : hexLinear("#2f86c9"));
  for (const cp of cps) {
    if (cp.center_3d) centerByIndex.set(cp.index, [cp.center_3d[0], cp.center_3d[1] + lift, cp.center_3d[2]]);
    if (cp.left_3d && cp.right_3d) {
      gatePos.push(cp.left_3d[0], cp.left_3d[1] + lift, cp.left_3d[2], cp.right_3d[0], cp.right_3d[1] + lift, cp.right_3d[2]);
      const c = colFor(cp); gateCol.push(...c, ...c);
    }
  }
  const gateGeo = new THREE.BufferGeometry();
  gateGeo.setAttribute("position", new THREE.Float32BufferAttribute(gatePos, 3));
  gateGeo.setAttribute("color", new THREE.Float32BufferAttribute(gateCol, 3));
  const gates = new THREE.LineSegments(gateGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.95, depthTest: false }));
  gates.frustumCulled = false; gates.renderOrder = 16;
  group.add(gates); T.cpLines = gates;

  const markerGeo = new THREE.OctahedronGeometry(1, 0);
  const markerMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.95, depthTest: false });
  const markers = new THREE.InstancedMesh(markerGeo, markerMat, Math.max(1, cps.length));
  markers.userData.pick = "checkpoint"; markers.userData.checkpoints = cps;
  markers.frustumCulled = false; markers.renderOrder = 17;
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1);
  const ms = clamp((T.radius || 800) * 0.011, 2.5, 9);
  cps.forEach((cp, i) => {
    const p = cp.center_3d || [0, -9999, 0];
    m.compose(new THREE.Vector3(p[0], p[1] + lift, p[2]), q, one.clone().multiplyScalar(ms));
    markers.setMatrixAt(i, m);
    const c = colFor(cp); markers.setColorAt(i, new THREE.Color(c[0], c[1], c[2]));
  });
  markers.instanceMatrix.needsUpdate = true;
  if (markers.instanceColor) markers.instanceColor.needsUpdate = true;
  group.add(markers); T.cpMarkers = markers;

  // start points (green spheres)
  const starts = data.start_points || [];
  if (starts.length) {
    const sg = new THREE.SphereGeometry(1, 14, 10);
    const sm = new THREE.MeshBasicMaterial({ color: 0x2f9e5b, depthTest: false, transparent: true, opacity: 0.95 });
    const startMesh = new THREE.InstancedMesh(sg, sm, starts.length);
    startMesh.userData.pick = "startpoint"; startMesh.userData.starts = starts;
    startMesh.frustumCulled = false; startMesh.renderOrder = 17;
    starts.forEach((sp, i) => {
      const p = sp.position || [0, -9999, 0];
      m.compose(new THREE.Vector3(p[0], p[1], p[2]), q, one.clone().multiplyScalar(3.2));
      startMesh.setMatrixAt(i, m);
    });
    startMesh.instanceMatrix.needsUpdate = true;
    group.add(startMesh); T.startMesh = startMesh;
  }

  // routes over checkpoint edges
  const routesGroup = new THREE.Group();
  const routeColors = ["#1f77b4", "#e0661c", "#2f9e5b", "#7a4be0", "#b38a00"].map(hexLinear);
  (data.routes_checkpoint_edges || []).forEach((r, ri) => {
    const pts = [];
    const seq = [];
    for (const e of r.edges || []) { if (!seq.length) seq.push(e[0]); seq.push(e[1]); }
    if (!seq.length && r.start_edge) seq.push(r.start_edge[0], r.start_edge[1]);
    const lift = 1.5 + ri * 2.0;
    for (let i = 1; i < seq.length; i++) {
      const a = centerByIndex.get(seq[i - 1]), b = centerByIndex.get(seq[i]);
      if (a && b) pts.push(a[0], a[1] + lift, a[2], b[0], b[1] + lift, b[2]);
    }
    if (pts.length < 6) return;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    const c = routeColors[ri % routeColors.length];
    const line = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: new THREE.Color(c[0], c[1], c[2]), transparent: true, opacity: 0.9 }));
    line.frustumCulled = false; line.renderOrder = 6;
    routesGroup.add(line);
  });
  trackGroup.add(group, routesGroup);
  T.cpGroup = group; T.routesGroup = routesGroup;
}

function frameAxesForNode(node) {
  const f = node.frame || {};
  const origin = f.origin || node.centroid_world || [0, 0, 0];
  const len = clamp((node.features?.quad_width || 60) * 0.32, 12, 80);
  const axes = [
    { name: "forward", vec: f.forward, color: 0x1f77b4 },
    { name: "up", vec: f.up, color: 0x2f9e5b },
    { name: "lateral", vec: f.lateral, color: 0xe0661c },
  ];
  return { origin, len, axes: axes.filter((a) => Array.isArray(a.vec)) };
}

function buildFramesAll(detail) {
  const group = new THREE.Group();
  const pos = [], col = [];
  const cols = { forward: hexLinear("#1f77b4"), up: hexLinear("#2f9e5b"), lateral: hexLinear("#e0661c") };
  for (const node of detail.nodes || []) {
    const { origin, len, axes } = frameAxesForNode(node);
    for (const a of axes) {
      pos.push(origin[0], origin[1], origin[2],
        origin[0] + a.vec[0] * len, origin[1] + a.vec[1] * len, origin[2] + a.vec[2] * len);
      const c = cols[a.name] || [1, 1, 1]; col.push(...c, ...c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  const lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.8 }));
  lines.frustumCulled = false; lines.renderOrder = 6;
  group.add(lines);
  trackGroup.add(group);
  T.framesGroup = group;
}

function segCentroidY(segmentId) {
  const row = segRowById.get(segmentId);
  const c = state.detail?.frames?.segment_centroids?.[row];
  return c ? c[1] : 0;
}

function buildCutsAll(detail) {
  const group = new THREE.Group();
  const pos = [];
  for (const s of detail.segments || []) {
    const y = segCentroidY(s.segment_id) + 0.4;
    for (const cut of [s.start_cut, s.end_cut]) {
      if (cut?.left && cut?.right) pos.push(cut.left[0], y, cut.left[1], cut.right[0], y, cut.right[1]);
    }
    if (s.start_mid && s.end_mid) pos.push(s.start_mid[0], y, s.start_mid[1], s.end_mid[0], y, s.end_mid[1]);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  const lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: theme.cut, transparent: true, opacity: 0.6 }));
  lines.frustumCulled = false; lines.renderOrder = 6;
  group.add(lines);
  trackGroup.add(group);
  T.cutsGroup = group;
}

/* ============================================================
   Highlight / selection visuals
============================================================ */
function segmentRowOfNode(nodeId) {
  const n = nodeById.get(nodeId);
  return n ? (segRowById.get(n.segment_id) ?? -1) : -1;
}
function selectedSegmentRow() {
  const s = state.selected; if (!s) return -1;
  if (s.type === "node") return segmentRowOfNode(s.node_id);
  if (s.type === "point" && state.points) return state.points.sections.segment.data[s.index] ?? -1;
  if (s.type === "triangle" && state.mesh) return state.mesh.triToSegment[state.mesh.sections.source_index.data[s.tri]] ?? -1;
  return -1;
}
function hoverSegmentRow() {
  const h = state.hover; if (!h) return -1;
  if (h.type === "node") return segmentRowOfNode(h.node_id);
  if (h.type === "point" && state.points) return state.points.sections.segment.data[h.index] ?? -1;
  return -1;
}
function applySegmentDimUniforms() {
  if (!T.pointsMat) return;
  const sel = selectedSegmentRow();
  for (const m of [T.pointsMat, T.pickMat]) {
    if (!m) continue;
    m.uniforms.uSelectedSegment.value = sel;
    m.uniforms.uHoverSegment.value = sel >= 0 ? -1 : hoverSegmentRow();
  }
}

function applyMeshOpacity() {
  if (!T.mesh) return;
  const base = parseFloat($("#meshOpacity")?.value || "0.85");
  T.mesh.material.opacity = base * (selectedSegmentRow() >= 0 ? 0.6 : 1);
}

function nodeBaseRange(getter) {
  let mn = Infinity, mx = -Infinity;
  for (const n of sortedNodes) { const v = getter(n); if (Number.isFinite(v)) { mn = Math.min(mn, v); mx = Math.max(mx, v); } }
  return [mn === Infinity ? 0 : mn, mx === -Infinity || mx === mn ? (mn + 1) : mx];
}
const KIND_COLORS = { plain: "#5b7f92", split: "#e0661c", merge: "#7a4be0", both: "#2f9e5b" };
function nodeColorFor(node, mode) {
  if (mode === "length") {
    const [a, b] = nodeBaseRange((n) => n.features?.segment_length ?? 36);
    return ramp(((node.features?.segment_length ?? 36) - a) / (b - a));
  }
  if (mode === "items") {
    const mx = Math.max(1, ...sortedNodes.map((n) => n.features?.item_box_count || 0));
    return ramp((node.features?.item_box_count || 0) / mx);
  }
  if (mode === "kind") {
    if (node.features?.is_split && node.features?.is_merge) return hexLinear(KIND_COLORS.both);
    if (node.features?.is_split) return hexLinear(KIND_COLORS.split);
    if (node.features?.is_merge) return hexLinear(KIND_COLORS.merge);
    return hexLinear(KIND_COLORS.plain);
  }
  return ramp(node.features?.progress ?? 0);
}

const _m4 = new THREE.Matrix4(), _q = new THREE.Quaternion(), _s = new THREE.Vector3(), _c = new THREE.Color();
const _bg = new THREE.Color();
function fade(rgb, f) {
  if (f >= 1) return rgb;
  _bg.set(theme.bg);
  return [_bg.r + (rgb[0] - _bg.r) * f, _bg.g + (rgb[1] - _bg.g) * f, _bg.b + (rgb[2] - _bg.b) * f];
}
function movedColor(dist) {
  const t = clamp(dist / Math.max(1, state.diff?.threshold_m || 18), 0, 1);
  const a = hexLinear("#2f9e5b"), b = hexLinear("#d99a12");
  return a.map((v, i) => v + (b[i] - v) * t);
}
function layoutNodes() {
  if (!T.nodesMesh) return;
  const radius = parseFloat($("#nodeRadius")?.value || "3.5");
  const mode = $("#nodeColorMode")?.value || "progress";
  const sel = state.selected, hov = state.hover;
  const selNodeId = sel?.type === "node" ? sel.node_id : -1;
  const hovNodeId = hov?.type === "node" ? hov.node_id : -1;
  const neighbors = new Set();
  if (selNodeId >= 0) {
    for (const e of [...(outgoing.get(selNodeId) || []), ...(incoming.get(selNodeId) || [])]) {
      neighbors.add(e.source); neighbors.add(e.target);
    }
  }
  const selEdgeEnds = sel?.type === "edge" ? new Set([sel.edge.source, sel.edge.target]) : null;
  const diffByNew = state.diff && $("#showDiffOverlay")?.checked ? state._diffByNewId : null;
  sortedNodes.forEach((node, i) => {
    const p = nodePos.get(node.node_id) || [0, -9999, 0];
    let scale = radius, color;
    const isSel = node.node_id === selNodeId, isHov = node.node_id === hovNodeId;
    if (isSel) scale *= 1.15; else if (isHov) scale *= 1.4;
    else if (selNodeId >= 0 && neighbors.has(node.node_id)) scale *= 1.18;
    else if (selEdgeEnds?.has(node.node_id)) scale *= 1.35;
    // colour
    const dm = diffByNew?.get(node.node_id);
    if (dm && !isSel && !isHov) {
      if (!dm.matched) color = hexLinear("#7a4be0");
      else {
        color = movedColor(dm.distance_m);
      }
    } else color = nodeColorFor(node, mode);
    let f = 1;                       // mix toward the background for context
    if (selNodeId >= 0 && !isSel && !neighbors.has(node.node_id)) f = 0.45;
    else if (sel?.type === "edge" && !selEdgeEnds.has(node.node_id)) f = 0.5;
    if (isSel) color = selectRGB();
    else if (isHov) { const h = new THREE.Color(theme.hover); color = [h.r, h.g, h.b]; }
    _m4.compose(new THREE.Vector3(p[0], p[1], p[2]), _q, _s.set(scale, scale, scale));
    T.nodesMesh.setMatrixAt(i, _m4);
    T.nodesMesh.setColorAt(i, _c.setRGB(...fade(color, f)));
  });
  T.nodesMesh.instanceMatrix.needsUpdate = true;
  if (T.nodesMesh.instanceColor) T.nodesMesh.instanceColor.needsUpdate = true;
}

function edgeStyle(e) {
  const sel = state.selected, hov = state.hover;
  let col = hexLinear(e.is_reverse ? theme.reverse : theme.link);
  if (e.split_flag) col = hexLinear(theme.split);
  else if (e.merge_flag) col = hexLinear(theme.merge);
  const factor = e.is_reverse ? 0.45 : 1.0;
  const h = new THREE.Color(theme.hover);
  if (sel?.type === "edge" && e.edge_id === sel.edge.edge_id) return { color: selectRGB(), factor: 2.6 };
  if (hov?.type === "edge" && e.edge_id === hov.edge.edge_id) return { color: [h.r, h.g, h.b], factor: 2.1 };
  if (sel?.type === "node") {
    if (e.source === sel.node_id || e.target === sel.node_id) return { color: selectRGB(), factor: e.is_reverse ? 0.45 : 1.3 };
    return { color: fade(col, 0.4), factor: factor * 0.8 };
  }
  if (sel?.type === "edge") return { color: fade(col, 0.5), factor: factor * 0.8 };
  if (hov?.type === "node" && (e.source === hov.node_id || e.target === hov.node_id)) return { color: [h.r, h.g, h.b], factor: e.is_reverse ? 0.45 : 1.5 };
  return { color: col, factor };
}


function layoutEdges() {
  if (!T.edgesMesh || !state.detail) return;
  const baseR = parseFloat($("#edgeRadius")?.value || "1.1");
  const showReverse = $("#showReverse")?.checked !== false;
  const up = new THREE.Vector3(0, 1, 0);
  const place = (mesh, instIdx, e, isArrow, arrowH) => {
    const a = nodePos.get(e.source), b = nodePos.get(e.target);
    if (!a || !b) { _m4.makeScale(0, 0, 0); mesh.setMatrixAt(instIdx, _m4); return; }
    const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b);
    const dir = B.clone().sub(A); const len = Math.max(0.001, dir.length()); dir.normalize();
    const quat = new THREE.Quaternion().setFromUnitVectors(up, dir);
    const st = edgeStyle(e);
    if (isArrow) {
      const r = baseR * st.factor * 2.1;
      const center = A.clone().add(dir.clone().multiplyScalar(len * 0.80 - arrowH / 2));
      _m4.compose(center, quat, _s.set(r, arrowH / 3, r));
    } else {
      const mid = A.clone().add(B).multiplyScalar(0.5);
      const r = baseR * st.factor;
      _m4.compose(mid, quat, _s.set(r, len, r));
    }
    mesh.setMatrixAt(instIdx, _m4);
    mesh.setColorAt(instIdx, _c.setRGB(st.color[0], st.color[1], st.color[2]));
  };
  (state.detail.edges || []).forEach((e, i) => {
    if (e.is_reverse && !showReverse) {
      _m4.makeScale(0, 0, 0); T.edgesMesh.setMatrixAt(i, _m4);
      T.edgesMesh.setColorAt(i, _c.setRGB(0, 0, 0));
      return;
    }
    place(T.edgesMesh, i, e, false, 0);
  });
  T.edgesMesh.instanceMatrix.needsUpdate = true;
  if (T.edgesMesh.instanceColor) T.edgesMesh.instanceColor.needsUpdate = true;

  if (T.arrowsMesh) {
    forwardEdges.forEach((e, i) => {
      const a = nodePos.get(e.source), b = nodePos.get(e.target);
      const len = a && b ? vecDist(a, b) : 10;
      const h = clamp(len * 0.22, 3, 16);
      place(T.arrowsMesh, i, e, true, h);
    });
    T.arrowsMesh.instanceMatrix.needsUpdate = true;
    if (T.arrowsMesh.instanceColor) T.arrowsMesh.instanceColor.needsUpdate = true;
  }
}

function updateSelFrames() {
  disposeDeep(selFrames);
  const targetId = state.selected?.type === "node" ? state.selected.node_id
    : (state.hover?.type === "node" && layers.frames ? state.hover.node_id : -1);
  if (targetId < 0) return;
  const node = nodeById.get(targetId); if (!node) return;
  const { origin, len, axes } = frameAxesForNode(node);
  for (const a of axes) {
    const dir = new THREE.Vector3(...a.vec);
    if (dir.lengthSq() < 1e-9) continue;
    const arrow = new THREE.ArrowHelper(dir.clone().normalize(), new THREE.Vector3(...origin), len, a.color, len * 0.18, len * 0.075);
    arrow.line.material.transparent = true; arrow.line.material.opacity = 0.95; arrow.line.material.depthTest = false;
    arrow.cone.material.depthTest = false;
    arrow.renderOrder = 20;
    selFrames.add(arrow);
  }
}

function pointWorld(idx) {
  if (!state.points) return null;
  const w = state.points.sections.world.data;
  return [w[idx * 3], w[idx * 3 + 1], w[idx * 3 + 2]];
}

function updateMarkers() {
  const sel = state.selected, hov = state.hover;
  const radius = parseFloat($("#nodeRadius")?.value || "3.5");
  // selected node halo
  if (sel?.type === "node") {
    const p = nodePos.get(sel.node_id);
    if (p) { selMarker.position.set(p[0], p[1], p[2]); selMarker.userData.r = radius * 2.3; selMarker.visible = true; }
  } else selMarker.visible = false;
  // hover node halo
  if (hov?.type === "node" && sel?.type !== "node") {
    const p = nodePos.get(hov.node_id);
    if (p) { hoverMarker.position.set(p[0], p[1], p[2]); hoverMarker.userData.r = radius * 2.1; hoverMarker.visible = true; }
  } else if (hov?.type === "edge") {
    const a = nodePos.get(hov.edge.source), b = nodePos.get(hov.edge.target);
    if (a && b) {
      hoverMarker.position.set((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2);
      hoverMarker.userData.r = Math.max(4, vecDist(a, b) * 0.16); hoverMarker.visible = true;
    }
  } else if (hov?.type === "checkpoint") {
    const p = hov.cp.center_3d;
    if (p) { hoverMarker.position.set(p[0], p[1], p[2]); hoverMarker.userData.r = 6; hoverMarker.visible = true; }
  } else hoverMarker.visible = false;
  // point marker: selected point wins over hovered point
  const pIdx = sel?.type === "point" ? sel.index : (hov?.type === "point" ? hov.index : -1);
  if (pIdx >= 0) {
    const p = pointWorld(pIdx);
    if (p) {
      pointMarker.position.set(p[0], p[1], p[2]);
      pointMarker.material.color.set(sel?.type === "point" ? theme.select : theme.hover);
      pointMarker.visible = true;
    }
  } else pointMarker.visible = false;
  if (sel?.type === "edge") {
    const a = nodePos.get(sel.edge.source), b = nodePos.get(sel.edge.target);
    if (a && b) {
      selMarker.position.set((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2);
      selMarker.userData.r = Math.max(5, vecDist(a, b) * 0.2); selMarker.visible = true;
    }
  }
}

function applyAllHighlights() {
  applyMeshOpacity();
  updateMeshColors();
  updateCutsVisibility();
  if (state.selected?.type === "node") ensureDetailedCuts(state.selected.node_id);
  applyHoverHighlights();
}
// Hover never recolours the mesh, so this stays cheap on large courses.
function applyHoverHighlights() {
  applySegmentDimUniforms();
  layoutNodes();
  layoutEdges();
  updateSelFrames();
  updateMarkers();
  const id = (e) => (e?.type === "node" ? e.node_id : e?.type === "point" && state.points ? nodeForRow(state.points.sections.segment.data[e.index])?.node_id : -1) ?? -1;
  profile.mark(id(state.selected), id(state.hover));
  updateReadout();
}
function nodeForRow(row) { return nodeForSegment(state.detail.frames.segment_ids[row]); }


/* ---------- detailed slice-cell overlay for the selected segment ---------- */
function updateCutsVisibility() {
  const hasSelNode = state.selected?.type === "node";
  if (T.cutsGroup) T.cutsGroup.visible = layers.cuts && !hasSelNode;
  if (T.detailedCuts) T.detailedCuts.visible = layers.cuts && hasSelNode;
}

async function ensureDetailedCuts(nodeId) {
  if (!layers.cuts || !state.detail) return;
  const node = nodeById.get(nodeId); if (!node) return;
  const segId = node.segment_id;
  const key = `${state.entry.dataset_id}:${segId}`;
  let full = state.segmentFullCache.get(key);
  if (!full) {
    try { full = await fetchJson(api(`segment/${segId}`, state.entry.dataset_id)); state.segmentFullCache.set(key, full); }
    catch (e) { log(`Could not load the slice cells: ${e.message}`, "err"); return; }
  }
  if (state.selected?.type !== "node" || state.selected.node_id !== nodeId) return;
  buildDetailedCuts(full);
}

function buildDetailedCuts(full) {
  if (!T.detailedCuts) {
    T.detailedCuts = new THREE.Group();
    trackGroup.add(T.detailedCuts);
  }
  disposeDeep(T.detailedCuts);
  const seg = full.segment;
  const y = segCentroidY(seg.segment_id) + 0.35;
  const triPos = [], edgePos = [];
  for (const slice of seg.slices || []) {
    for (const cell of slice.cells || []) {
      if (!cell || cell.length < 3) continue;
      for (let i = 1; i < cell.length - 1; i++) {
        triPos.push(cell[0][0], y, cell[0][1], cell[i][0], y, cell[i][1], cell[i + 1][0], y, cell[i + 1][1]);
      }
      for (let i = 0; i < cell.length; i++) {
        const a = cell[i], b = cell[(i + 1) % cell.length];
        edgePos.push(a[0], y + 0.15, a[1], b[0], y + 0.15, b[1]);
      }
    }
  }
  if (triPos.length) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(triPos, 3));
    const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: theme.select, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false, depthTest: false }));
    mesh.frustumCulled = false; mesh.renderOrder = 20;
    T.detailedCuts.add(mesh);
  }
  for (const cut of [seg.start_cut, seg.end_cut]) {
    if (cut?.left && cut?.right) edgePos.push(cut.left[0], y + 0.4, cut.left[1], cut.right[0], y + 0.4, cut.right[1]);
  }
  if (seg.start_mid && seg.end_mid) edgePos.push(seg.start_mid[0], y + 0.4, seg.start_mid[1], seg.end_mid[0], y + 0.4, seg.end_mid[1]);
  if (edgePos.length) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(edgePos, 3));
    const lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: theme.select, transparent: true, opacity: 0.95, depthTest: false }));
    lines.frustumCulled = false; lines.renderOrder = 21;
    T.detailedCuts.add(lines);
  }
  updateCutsVisibility();
}

/* ---------- diff overlay ---------- */
function buildDiffGroup() {
  if (T.diffGroup) { trackGroup.remove(T.diffGroup); disposeDeep(T.diffGroup); T.diffGroup = null; }
  state._diffByNewId = null;
  if (!state.diff?.parent_centroids?.length) return;
  const diff = state.diff;
  const byNew = new Map(), byParent = new Map();
  for (const m of diff.matches || []) {
    byNew.set(m.new_id, m);
    if (!byParent.has(m.parent_id) || m.distance_m < byParent.get(m.parent_id).distance_m) byParent.set(m.parent_id, m);
  }
  state._diffByNewId = byNew;
  const cents = diff.parent_centroids;
  const geo = new THREE.SphereGeometry(1, 14, 10);
  const mat = new THREE.MeshBasicMaterial({ wireframe: true, transparent: true, opacity: 0.55, depthTest: false });
  const mesh = new THREE.InstancedMesh(geo, mat, cents.length);
  mesh.frustumCulled = false; mesh.renderOrder = 15;
  const unmatched = new Set(diff.unmatched_parent_ids || []);
  const baseR = parseFloat($("#nodeRadius")?.value || "3.5");
  cents.forEach((p, i) => {
    const pid = (diff.parent_node_ids || [])[i];
    const isUn = unmatched.has(pid);
    const dist = byParent.get(pid)?.distance_m ?? 999;
    const col = isUn ? hexLinear("#d63a2f") : movedColor(dist);
    const sc = baseR * (isUn ? 1.7 : 1.2);
    _m4.compose(new THREE.Vector3(p[0], p[1] + 1.2, p[2]), _q, _s.set(sc, sc, sc));
    mesh.setMatrixAt(i, _m4);
    mesh.setColorAt(i, _c.setRGB(col[0], col[1], col[2]));
  });
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  const group = new THREE.Group(); group.add(mesh);
  trackGroup.add(group);
  T.diffGroup = group;
  applyLayers();
}

/* ---------- layer / UI application ---------- */
function applyLayers() {
  if (T.mesh) T.mesh.visible = layers.mesh;
  if (T.meshWire) T.meshWire.visible = layers.mesh && $("#meshWire").checked;
  if (T.points) T.points.visible = layers.points;
  if (T.pickPoints) T.pickPoints.visible = layers.points;
  if (T.nodesMesh) T.nodesMesh.visible = layers.graph;
  if (T.edgesMesh) T.edgesMesh.visible = layers.graph && layers.edges;
  if (T.arrowsMesh) T.arrowsMesh.visible = layers.graph && layers.edges && $("#showArrows")?.checked !== false;
  if (T.cpGroup) T.cpGroup.visible = layers.checkpoints;
  if (T.routesGroup) T.routesGroup.visible = layers.routes;
  if (T.framesGroup) T.framesGroup.visible = layers.frames;
  if (T.diffGroup) T.diffGroup.visible = layers.graph && $("#showDiffOverlay")?.checked !== false && !!state.diff;
  grid.visible = layers.grid;
  updateCutsVisibility();
  syncLayerToggles();
}

function applyUiToScene(rebuildPoints = true) {
  if (T.mesh) T.mesh.material.opacity = parseFloat($("#meshOpacity")?.value || "0.85");
  if (T.meshWire) T.meshWire.visible = layers.mesh && $("#meshWire").checked;
  applyMeshOpacity();
  syncPointUniforms();
  layoutNodes(); layoutEdges();
  if (T.arrowsMesh) T.arrowsMesh.visible = layers.graph && layers.edges && $("#showArrows")?.checked !== false;
  if (rebuildPoints && state.points && state.entry) {
    const wantStride = pointsStride();
    if (wantStride !== state.points.stride) {
      const payload = state.cache.get(state.entry.dataset_id);
      if (payload) { buildPoints(payload); applyLayers(); }
    }
  }
}

/* ============================================================
   Picking (raycast instanced meshes + GPU point-index pass)
============================================================ */
const raycaster = new THREE.Raycaster();
let lastMeshPickAt = 0;

function entityKey(h) {
  if (!h) return "";
  return `${h.type}:${h.node_id ?? h.edge?.edge_id ?? h.index ?? h.cp?.index ?? h.tri ?? h.start?.index ?? ""}`;
}

function gpuPickPoint() {
  if (!T.pickPoints || !pickRT) return -1;
  const w = pickRT.width, h = pickRT.height;
  if (!w || !h) return -1;
  const x = clamp(Math.floor((pointerNDC.x * 0.5 + 0.5) * w), 0, w - 1);
  const y = clamp(Math.floor((pointerNDC.y * 0.5 + 0.5) * h), 0, h - 1);
  try {
    const prevRT = renderer.getRenderTarget();
    renderer.setRenderTarget(pickRT);
    renderer.render(pickScene, camera);
    renderer.readRenderTargetPixels(pickRT, x, y, 1, 1, pickPixel);
    renderer.setRenderTarget(prevRT);
  } catch (e) { return -1; }
  if (pickPixel[3] < 10) return -1;
  const idx = pickPixel[0] | (pickPixel[1] << 8) | (pickPixel[2] << 16);
  return idx > 0 ? idx - 1 : -1;
}

function updateHover(force = false) {
  if (!state.detail) return;
  raycaster.setFromCamera(pointerNDC, camera);
  let hit = null;
  // nodes
  if (layers.graph && T.nodesMesh?.visible) {
    const hits = raycaster.intersectObject(T.nodesMesh, false);
    if (hits.length && hits[0].instanceId !== undefined) {
      const node = sortedNodes[hits[0].instanceId];
      if (node) hit = { type: "node", node_id: node.node_id, node };
    }
  }
  // edges / arrows
  if (!hit && layers.graph && layers.edges) {
    const objs = [T.edgesMesh, T.arrowsMesh].filter((o) => o?.visible);
    if (objs.length) {
      const hits = raycaster.intersectObjects(objs, false);
      if (hits.length && hits[0].instanceId !== undefined) {
        const edge = hits[0].object === T.arrowsMesh
          ? (T.arrowsMesh.userData.forwardEdges || [])[hits[0].instanceId]
          : (state.detail.edges || [])[hits[0].instanceId];
        if (edge) hit = { type: "edge", edge, edge_id: edge.edge_id };
      }
    }
  }
  // checkpoints / start points
  if (!hit && layers.checkpoints) {
    const objs = [T.cpMarkers, T.startMesh].filter((o) => o?.visible);
    if (objs.length) {
      const hits = raycaster.intersectObjects(objs, false);
      if (hits.length && hits[0].instanceId !== undefined) {
        if (hits[0].object === T.startMesh) hit = { type: "startpoint", start: T.startMesh.userData.starts[hits[0].instanceId] };
        else {
          const cp = (T.cpMarkers.userData.checkpoints || [])[hits[0].instanceId];
          if (cp) hit = { type: "checkpoint", cp };
        }
      }
    }
  }
  // points (GPU index pass)
  if (!hit && layers.points && T.points?.visible) {
    const idx = gpuPickPoint();
    if (idx >= 0 && idx < (state.points?.N ?? 0)) hit = { type: "point", index: idx };
  }
  // mesh triangles (throttled; brute-force raycast over the KCL mesh)
  const now = performance.now();
  if (!hit && !force && state.hover?.type === "triangle" && now - lastMeshPickAt <= 160) {
    pointerDirty = true;            // too soon to raycast again; keep the last answer instead of flickering
    return;
  }
  if (!hit && layers.mesh && T.mesh?.visible && (force || now - lastMeshPickAt > 160)) {
    lastMeshPickAt = now;
    const hits = raycaster.intersectObject(T.mesh, false);
    if (hits.length && hits[0].faceIndex !== undefined && hits[0].faceIndex !== null) {
      hit = { type: "triangle", tri: hits[0].faceIndex, point: hits[0].point };
    }
  }
  setHover(hit);
}

function setHover(hit, showCard = true) {
  const changed = entityKey(hit) !== entityKey(state.hover);
  state.hover = hit;
  renderer.domElement.style.cursor = hit ? "pointer" : "grab";
  if (showCard) updateHoverCard(changed);
  if (changed) applyHoverHighlights();
}

function updateHoverCard(rewrite = false) {
  const card = $("#hoverCard");
  if (!state.hover) { card.hidden = true; return; }
  if (rewrite || card.hidden) {
    const { title, body } = hoverSummary(state.hover);
    card.innerHTML = `<b>${esc(title)}</b><span>${esc(body)}</span>`;
    card.hidden = false;
  }
  const r = wrap.getBoundingClientRect();
  const x = pointerClient.x - r.left, y = pointerClient.y - r.top;
  const w = card.offsetWidth, h = card.offsetHeight;
  card.style.left = `${x + 18 + w > r.width ? Math.max(6, x - w - 14) : x + 18}px`;
  card.style.top = `${y + 18 + h > r.height ? Math.max(6, y - h - 14) : y + 18}px`;
}

const pct = (v) => (Number.isFinite(v) ? `${fmtNum(v * 100, 1)}%` : "—");
const metres = (v, d = 1) => (Number.isFinite(v) ? `${fmtNum(v, d)} m` : "—");
const collisionName = (code) => state.detail?.collision_type_names?.[String(code)] || `Type ${code}`;
const kindWords = (f = {}) => [f.is_split && "split", f.is_merge && "merge"].filter(Boolean).join(" and ");

function hoverSummary(h) {
  if (h.type === "node") {
    const f = h.node.features || {}, k = kindWords(f);
    return { title: `Node ${h.node.node_id}${k ? `, ${k}` : ""}`,
      body: `${pct(f.progress)} of the lap\n${metres(f.segment_length)} long, ${metres(f.quad_width)} wide${f.item_box_count ? `\n${f.item_box_count} item boxes` : ""}` };
  }
  if (h.type === "edge") {
    const e = h.edge;
    return { title: `Link ${e.source} → ${e.target}`, body: `${e.is_reverse ? "Reverse" : "Forward"}${e.split_flag ? ", at a split" : ""}${e.merge_flag ? ", at a merge" : ""}\n${pct(e.delta_progress)} of the lap` };
  }
  if (h.type === "point") {
    const d = pointInspectorData(h.index);
    return { title: d.collisionName, body: `Point ${fmtInt(h.index)} in node ${d.node?.node_id ?? "—"}\n${d.world.map((v) => fmtNum(v, 1)).join(", ")}` };
  }
  if (h.type === "checkpoint") return { title: `Checkpoint ${h.cp.index}`, body: `${cpType(h.cp)}\n${metres(h.cp.width)} wide` };
  if (h.type === "startpoint") return { title: "Start position", body: `Facing ${fmtNum(h.start?.rotation?.[1], 1)}°` };
  const src = state.mesh.sections.source_index.data[h.tri];
  const row = state.mesh.triToSegment[src] ?? -1;
  return { title: collisionName(state.mesh.sections.collision.data[h.tri]),
    body: `Triangle ${src}\n${row >= 0 ? `Part of node ${nodeForRow(row)?.node_id ?? "—"}` : "Not sampled by any node"}` };
}
const cpType = (cp) => ({ lap_counter: "Lap counter", key_checkpoint: "Key checkpoint", normal: "Normal" }[cp.type] || prettyName(cp.type));

/* ---------- selection ---------- */
function select(sel) {
  state.selected = sel;
  applyAllHighlights();
  showTab("inspect");
  renderInspector();
  $("#panel-inspect").scrollTop = 0;
}
function pinFromHover() {
  const h = state.hover; if (!h) return;
  if (h.type === "node") select({ type: "node", node_id: h.node_id });
  else if (h.type === "edge") select({ type: "edge", edge: h.edge, edge_id: h.edge_id });
  else if (h.type === "point") select({ type: "point", index: h.index });
  else if (h.type === "checkpoint") select({ type: "checkpoint", cp: h.cp });
  else if (h.type === "startpoint") select({ type: "startpoint", start: h.start });
  else if (h.type === "triangle") {
    const src = state.mesh.sections.source_index.data[h.tri];
    const row = state.mesh.triToSegment[src] ?? -1;
    const node = row >= 0 ? nodeForRow(row) : null;
    select(node ? { type: "node", node_id: node.node_id } : { type: "triangle", tri: h.tri, source: src });
  }
}
function clearSelection() {
  if (!state.selected) return;
  state.selected = null;
  applyAllHighlights();
  renderInspector();
}
function pinNodeById(nodeId, fly = false) {
  if (!nodeById.has(nodeId)) return;
  select({ type: "node", node_id: nodeId });
  if (fly) { stopTour(); flyToNode(nodeId); }
}
function pinEdgeById(edgeId) {
  const e = (state.detail?.edges || []).find((x) => x.edge_id === edgeId);
  if (e) select({ type: "edge", edge: e, edge_id: e.edge_id });
}
function pinCheckpoint(index) {
  const cp = (state.checkpoints?.checkpoints || []).find((c) => c.index === index);
  if (cp) { layers.checkpoints = true; applyLayers(); select({ type: "checkpoint", cp }); }
}
function neighbour(nodeId, dir) {
  const i = mainNodes.findIndex((n) => n.node_id === nodeId);
  if (i >= 0) return mainNodes[(i + dir + mainNodes.length) % mainNodes.length].node_id;
  const list = (dir > 0 ? outgoing : incoming).get(nodeId)?.filter((e) => !e.is_reverse) || [];
  return list.length ? (dir > 0 ? list[0].target : list[0].source) : null;
}
function stepNode(dir) {
  if (!mainNodes.length) return;
  const s = state.selected;
  setHover(null);
  const id = s?.type === "node" ? neighbour(s.node_id, dir) : (dir > 0 ? mainNodes[0] : mainNodes[mainNodes.length - 1]).node_id;
  if (id !== null) pinNodeById(id, true);
}


function focusSelection() {
  const s = state.selected || state.hover; if (!s) return;
  if (s.type === "node") flyToNode(s.node_id);
  else if (s.type === "point") {
    const p = pointWorld(s.index);
    const row = state.points.sections.segment.data[s.index];
    const segId = state.detail.frames.segment_ids[row];
    const node = sortedNodes.find((n) => n.segment_id === segId);
    if (p) flyTo(p, clamp((node?.features?.quad_width || 120) * 1.1, 60, 700), 750);
  } else if (s.type === "edge") {
    const a = nodePos.get(s.edge.source), b = nodePos.get(s.edge.target);
    if (a && b) flyTo([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2], clamp(vecDist(a, b) * 2.2 + 80, 120, 1200), 750);
  } else if (s.type === "checkpoint") {
    if (s.cp.center_3d) flyTo(s.cp.center_3d, clamp((s.cp.width || 100) * 1.4, 100, 900), 750);
  } else if (s.type === "triangle") {
    const pos = state.mesh.sections.positions.data;
    const c = [(pos[s.tri * 9] + pos[s.tri * 9 + 3] + pos[s.tri * 9 + 6]) / 3,
               (pos[s.tri * 9 + 1] + pos[s.tri * 9 + 4] + pos[s.tri * 9 + 7]) / 3,
               (pos[s.tri * 9 + 2] + pos[s.tri * 9 + 5] + pos[s.tri * 9 + 8]) / 3];
    flyTo(c, 160, 750);
  }
}

/* pointer wiring */
function setPointerFromEvent(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointerClient = { x: e.clientX, y: e.clientY };
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  pointerDirty = true;
}
renderer.domElement.addEventListener("pointermove", (e) => { setPointerFromEvent(e); if (dragging) $("#hoverCard").hidden = true; else updateHoverCard(); });
renderer.domElement.addEventListener("pointerdown", (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY }; pointerDownAt = performance.now(); dragging = true;
  setPointerFromEvent(e);
});

window.addEventListener("pointerup", (e) => {
  const wasDragging = dragging; dragging = false;
  if (!wasDragging || !pointerDownPos) return;
  const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  const dt = performance.now() - pointerDownAt;
  pointerDownPos = null;
  if (moved > 6 || dt > 450) return;
  if (e.target !== renderer.domElement) return;
  setPointerFromEvent(e);
  updateHover(true);
  if (state.hover) pinFromHover(); else clearSelection();
});
renderer.domElement.addEventListener("dblclick", (e) => {
  setPointerFromEvent(e); updateHover(true);
  if (state.hover) pinFromHover();
  focusSelection();
});
renderer.domElement.addEventListener("pointerleave", () => {
  pointerNDC.set(-2, -2); pointerDirty = false;
  setHover(null);
});

/* ============================================================
   Lap profile
============================================================ */
const profile = createProfile($("#profileCanvas"), {
  onHover(id) { if (state.tour) return; setHover(id >= 0 ? { type: "node", node_id: id, node: nodeById.get(id) } : null, false); $("#hoverCard").hidden = true; },
  onSelect(id) { state.hover = null; pinNodeById(id, true); },
});
const primaryRoute = () => String(Math.min(...(state.detail.routes || []).map((r) => r.route_id).filter(Number.isFinite), Infinity));

function buildProfileData(payload) {
  const prog = (n) => n.features?.progress ?? 0;
  const byProg = (a, b) => prog(a) - prog(b) || a.node_id - b.node_id;
  const r0 = primaryRoute();
  const onMain = (n) => (n.progress_by_route ? r0 in n.progress_by_route : (n.routes || []).map(String).includes(r0));
  mainNodes = sortedNodes.filter(onMain).sort(byProg);
  if (mainNodes.length < 2) mainNodes = [...sortedNodes].sort(byProg);
  const mainSet = new Set(mainNodes);
  const gaps = mainNodes.slice(1).map((n, i) => prog(n) - prog(mainNodes[i])).filter((g) => g > 0).sort((a, b) => a - b);
  const gap = gaps[gaps.length >> 1] || 1 / Math.max(1, mainNodes.length);
  const { mix } = payload.derived;
  const make = (n, x1, branch, follows) => {
    const row = segRowById.get(n.segment_id) ?? -1, f = n.features || {};
    const parts = []; let total = 0;
    if (row >= 0) for (let c = 0; c < 32; c++) { const v = mix[row * 32 + c]; if (v) { parts.push([c, v]); total += v; } }
    return { id: n.node_id, x0: prog(n), x1: Math.max(x1, prog(n) + 1e-6), branch, follows,
      elevation: nodePos.get(n.node_id)?.[1], width: f.quad_width, length: f.segment_length,
      split: !!f.is_split, merge: !!f.is_merge, items: f.item_box_count || 0,
      mix: parts.map(([c, v]) => [COLLISION_COLORS[c], v / total]) };
  };
  const list = mainNodes.map((n, i) => make(n, i + 1 < mainNodes.length ? prog(mainNodes[i + 1]) : Math.min(Math.max(1, prog(n)), prog(n) + gap * 1.5), false));
  // branches: walk each alternative in link order so its dashed line stays connected
  const seen = new Set();
  const fwd = (id, map, end) => (map.get(id) || []).filter((e) => !e.is_reverse).map((e) => nodeById.get(e[end])).filter((n) => n && !mainSet.has(n));
  const branchNodes = sortedNodes.filter((n) => !mainSet.has(n)).sort(byProg);
  for (const start of [...branchNodes.filter((n) => !fwd(n.node_id, incoming, "source").length), ...branchNodes]) {
    let n = start, prev = null;
    while (n && !seen.has(n)) {
      seen.add(n);
      const next = fwd(n.node_id, outgoing, "target").find((m) => !seen.has(m));
      list.push(make(n, next && prog(next) > prog(n) ? prog(next) : Math.min(1, prog(n) + gap), true, prev));
      prev = n.node_id; n = next;
    }
  }
  profile.setData(list);
}
function readoutFor(id) {
  const n = nodeById.get(id); if (!n) return "";
  const f = n.features || {}, m = $("#profileMetric").value;
  const v = m === "elevation" ? nodePos.get(id)?.[1] : m === "width" ? f.quad_width : f.segment_length;
  return `Node ${id} at ${pct(f.progress)}\n${metres(v)}${f.item_box_count ? `, ${f.item_box_count} item box${f.item_box_count > 1 ? "es" : ""}` : ""}`;
}
function updateReadout() {
  if (state.tour) return;
  const h = state.hover?.type === "node" ? state.hover.node_id : state.selected?.type === "node" ? state.selected.node_id : null;
  $("#profileReadout").textContent = h === null ? "" : readoutFor(h);
  const cv = $("#profileCanvas"), n = nodeById.get(h);
  if (n) { cv.setAttribute("aria-valuenow", Math.round((n.features?.progress ?? 0) * 100)); cv.setAttribute("aria-valuetext", readoutFor(h).replace("\n", ", ")); }
}

/* ============================================================
   Inspector
============================================================ */
const openSecs = new Set();         // which sections stay open as you move between items
const sec = (id, title, inner) => `<details class="sec" data-sec="${id}" ${openSecs.has(id) ? "open" : ""}><summary>${esc(title)}</summary><div>${inner}</div></details>`;
const block = (title, inner) => `<section class="block"><h2>${esc(title)}</h2>${inner}</section>`;
function show(v) {
  if (v === null || v === undefined || v === "") return "—";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") return Math.abs(v) >= 10000 ? fmtInt(v) : fmtNum(v);
  if (Array.isArray(v)) return v.map((x) => (typeof x === "object" && x ? JSON.stringify(x) : typeof x === "number" ? fmtNum(x) : String(x))).join(", ") || "—";
  if (typeof v === "object") return Object.entries(v).map(([k, x]) => `${k}: ${show(x)}`).join(", ");
  return String(v);
}
const kv = (rows) => `<dl class="kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(show(v))}</dd>`).join("")}</dl>`;
const facts = (rows) => `<dl class="facts">${rows.map(([k, v, u]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}${u ? ` <small>${esc(u)}</small>` : ""}</dd></div>`).join("")}</dl>`;
const actBtn = (label, action, val = "") => `<button class="btn" data-action="${action}" data-val="${val}">${esc(label)}</button>`;
const chip = (label, action, val) => `<button class="chip" data-action="${action}" data-val="${val}">${esc(label)}</button>`;
const warningsHtml = (w) => (w?.length ? `<div class="warn-box">${esc(w.join("\n"))}</div>` : "");
function head(title, sub, nav = "") {
  return `<div class="i-head sel"><h1>${esc(title)}</h1><div class="i-nav">${nav}<button class="icon-btn" data-action="clear" aria-label="Clear selection" data-tip="Clear Esc">${icon("close")}</button></div><p>${esc(sub)}</p></div>`;
}
const nodeForSegment = (segId) => sortedNodes.find((n) => n.segment_id === segId);
const num = (v, d = 1) => (Number.isFinite(v) ? fmtNum(v, d) : "—");

function canonicalOfPoint(idx) {
  const row = state.points.sections.segment.data[idx];
  const w = pointWorld(idx);
  const frames = state.detail.frames;
  const origin = frames.segment_origins[row];
  const basis = frames.segment_bases[row]; // rows; columns are forward/up/lateral
  const d = [w[0] - origin[0], w[1] - origin[1], w[2] - origin[2]];
  const canon = [0, 1, 2].map((j) => basis[0][j] * d[0] + basis[1][j] * d[1] + basis[2][j] * d[2]);
  return { row, world: w, canonical: canon, origin, basis };
}
function pointInspectorData(idx) {
  const { row, world, canonical, origin } = canonicalOfPoint(idx);
  const segId = state.detail.frames.segment_ids[row];
  const code = state.points.sections.collision.data[idx];
  const sourceTri = state.points.sections.source_triangle.data[idx];
  const triRow = state.mesh?.sourceToTriRow.get(sourceTri) ?? -1;
  let tri = null;
  if (triRow >= 0) {
    const pos = state.mesh.sections.positions.data;
    const verts = [0, 1, 2].map((v) => [pos[(triRow * 3 + v) * 3], pos[(triRow * 3 + v) * 3 + 1], pos[(triRow * 3 + v) * 3 + 2]]);
    const triCode = state.mesh.sections.collision.data[triRow];
    tri = { row: triRow, verts, code: triCode, name: state.detail.collision_type_names?.[String(triCode)] || `Type ${triCode}`,
            area: triArea(verts[0], verts[1], verts[2]),
            centroid: [0, 1, 2].map((k) => (verts[0][k] + verts[1][k] + verts[2][k]) / 3) };
  }
  const scales = state.detail.normalization?.scales;
  const normalized = scales ? canonical.map((v, i) => v / (scales[i] ?? scales[0])) : null;
  const centroid = state.detail.frames.segment_centroids[row];
  return {
    index: idx, row, segmentId: segId, node: nodeForSegment(segId),
    indexInSegment: state.points.sections.index_in_segment.data[idx],
    world, canonical, normalized, origin, centroid,
    code, collisionName: state.detail.collision_type_names?.[String(code)] || `Type ${code}`,
    sourceTri, tri,
    distOrigin: Math.hypot(...canonical),
    distCentroid: centroid ? vecDist(world, centroid) : null,
  };
}

const segAggCache = new Map();
function segmentAggregates(row) {
  const key = `${state.entry.dataset_id}:${row}`;
  if (segAggCache.has(key)) return segAggCache.get(key);
  const start = state.points.segmentOffsets[row], end = state.points.segmentOffsets[row + 1];
  const coll = state.points.sections.collision.data;
  const src = state.points.sections.source_triangle.data;
  const hist = new Map(); const sources = new Set();
  let sMin = Infinity, sMax = -Infinity;
  const names = state.detail.collision_type_names || {};
  for (let i = start; i < end; i++) {
    hist.set(coll[i], (hist.get(coll[i]) || 0) + 1);
    sources.add(src[i]);
    if (src[i] < sMin) sMin = src[i]; if (src[i] > sMax) sMax = src[i];
  }
  const total = Math.max(1, end - start);
  const histogram = [...hist.entries()].map(([code, count]) => ({
    code, name: names[String(code)] || `Type ${code}`, count, pct: (100 * count) / total,
    color: COLLISION_COLORS[code & 31],
  })).sort((a, b) => b.count - a.count);
  const agg = { count: end - start, histogram, uniqueSources: sources.size,
                sourceMin: sMin === Infinity ? null : sMin, sourceMax: sMax === -Infinity ? null : sMax };
  segAggCache.set(key, agg);
  return agg;
}

function mixHtml(agg) {
  return `<div class="mix" role="img" aria-label="${esc(agg.histogram.map((h) => `${h.name} ${h.pct.toFixed(0)}%`).join(", "))}">${agg.histogram.map((h) => `<i style="flex:${h.count};background:${h.color}"></i>`).join("")}</div>` +
    agg.histogram.map((h) => `<div class="k-row"><i style="background:${h.color}"></i><span>${esc(h.name)}</span><span class="c">${h.pct.toFixed(1)}%</span></div>`).join("");
}

function trackInspector() {
  const d = state.detail, s = d.summary || {}, g = d.graph || {}, m = d.metadata || {}, norm = d.normalization, side = d.sidecar || {};
  const lap = (d.routes || []).find((r) => r.lap_cycle_length_m)?.lap_cycle_length_m;
  return `<div class="i-head"><h1>${esc(prettyName(d.track))}</h1><p>${{ baseline: "Baseline dataset", custom: "Added from a file", recompute: "Recomputed with changed settings" }[d.source] || esc(d.source)}. Select anything on the course or the profile to inspect it.</p></div>
    ${warningsHtml(s.warnings)}
    ${facts([["Lap length", fmtInt(lap), lap ? "m" : ""], ["Nodes", fmtInt(s.segments)], ["Links", fmtInt(s.graph_edges)],
      ["Points", fmtInt(s.points)], ["Triangles", fmtInt(s.kcl_triangles)], ["Routes", fmtInt(s.routes)]])}
    ${sec("t-data", "Dataset", kv([["Dataset ID", d.dataset_id], ["Parent track", d.parent_track], ["Original file", side.original_filename], ["Created", side.created],
      ["KMP source", m.kmp_source], ["KCL path", m.kcl_path], ["Units", m.coordinate_units], ["Units per metre", m.units_per_meter], ["Normalized", d.normalized], ["Normalization error", side.normalization_error]].filter(([, v]) => v !== undefined && v !== null)))}
    ${sec("t-graph", "Graph", kv([["Closed loop", g.is_cycle], ["Cycle scope", g.cycle_scope], ["Forward links", g.forward_edge_count], ["Reverse links", g.reverse_edge_count],
      ["Item boxes assigned", `${g.item_boxes?.assigned ?? "—"} of ${g.item_boxes?.total ?? "—"}`], ["Lap counters", g.race?.lap_counters], ["Laps", g.race?.stage_info?.lap_count],
      ["g_i embedding", g.geometry_embedding?.status], ["Features", g.feature_names]]))}
    ${sec("t-samp", "Sampling and clipping", kv([["Points kept", s.points], ["Empty segments", s.empty_segments], ["FPS segments", s.fps_segments], ["Candidate-cap segments", s.candidate_cap_segments], ["Canonical frames", s.canonical_frames], ...Object.entries(s.clipping || {})]))}
    ${sec("t-sub", "Subdivision", kv(Object.entries(s.subdivision || {})))}
    ${sec("t-rej", "Rejected triangles", kv(Object.entries(s.kcl_rejected || {})))}
    ${sec("t-norm", "Normalization", norm ? kv([["Mode", norm.mode], ["Points in statistics", norm.point_count], ["Uniform std (m)", norm.uniform_std_m], ["Scales", norm.scales], ["Tracks in statistics", (norm.statistics_tracks || []).length], ["Formula", norm.formula]]) : `<p class="hint">Not normalized, so raw values are shown.${side.normalization_error ? ` ${esc(side.normalization_error)}` : ""}</p>`)}
    ${sec("t-cfg", "Settings used", kv(Object.entries(s.config || {})))}`;
}

function nodeInspector(node) {
  const d = state.detail, seg = segById.get(node.segment_id) || {}, row = segRowById.get(node.segment_id) ?? -1;
  const agg = row >= 0 && state.points ? segmentAggregates(row) : null;
  const f = node.features || {}, nf = node.normalized_features, fr = node.frame || {};
  const ins = incoming.get(node.node_id) || [], outs = outgoing.get(node.node_id) || [];
  const k = kindWords(f);
  const nav = `<button class="icon-btn" data-action="step" data-val="-1" aria-label="Previous node" data-tip="Previous ←">${icon("prev")}</button><button class="icon-btn" data-action="step" data-val="1" aria-label="Next node" data-tip="Next →">${icon("next")}</button>`;
  const links = (list) => list.map((e) => chip(`${e.source} → ${e.target}${e.is_reverse ? " (rev)" : ""}`, "select-edge", e.edge_id)).join("") || "—";
  const nodesIn = [...new Set(ins.filter((e) => !e.is_reverse).map((e) => e.source))], nodesOut = [...new Set(outs.filter((e) => !e.is_reverse).map((e) => e.target))];
  return `${head(`Node ${node.node_id}`, `${pct(f.progress)} of the lap${k ? `, ${k}` : ""}${node.segment_id !== node.node_id ? `, segment ${node.segment_id}` : ""}`, nav)}
    <div class="i-actions">${actBtn("Fly here", "focus")}${actBtn(layers.cuts ? "Hide slice cells" : "Show slice cells", "toggle-cuts")}${actBtn("Copy JSON", "copy")}</div>
    ${facts([["Length", num(f.segment_length ?? seg.length_m), "m"], ["Width", num(f.quad_width), "m"], ["Area", fmtInt(seg.area_m2), "m²"],
      ["Points", fmtInt(seg.n_points ?? agg?.count)], ["Item boxes", String(f.item_box_count ?? "—")], ["Checkpoint", String(node.primary_checkpoint ?? "—")]])}
    ${agg ? block("Collision types", mixHtml(agg)) : ""}
    ${block("Connected nodes", `<div class="link-row"><span>Before</span><div class="chips">${nodesIn.map((id) => chip(id, "select-node", id)).join("") || "—"}</div></div><div class="link-row"><span>After</span><div class="chips">${nodesOut.map((id) => chip(id, "select-node", id)).join("") || "—"}</div></div>`)}
    ${sec("n-feat", "Features", `<table class="tbl"><tr><th>Feature</th><th>Raw</th><th>Normalized</th></tr>${Object.keys({ ...f, ...nf }).map((key) => `<tr><td>${esc(key)}</td><td>${esc(show(f[key]))}</td><td>${esc(nf ? show(nf[key]) : "—")}</td></tr>`).join("")}</table>
      <p class="vec">Raw vector: ${esc(show(node.feature_vector))}</p>${nf ? `<p class="vec">Normalized vector: ${esc(show(node.normalized_feature_vector))}</p><p class="hint">${esc(d.graph?.normalization?.frame_semantics || "")}</p>` : ""}`)}
    ${sec("n-samp", "Sampling", kv([["Requested density (pts/m²)", seg.requested_density_per_m2], ["Expected points", seg.expected_points], ["Candidate points", seg.candidate_points], ["Candidate density (pts/m²)", seg.candidate_density_per_m2],
      ["Candidate cap reached", seg.candidate_cap_applied], ["FPS applied", seg.fps_applied], ["Source triangles", agg?.uniqueSources], ["Source range", agg?.sourceMin == null ? null : `${agg.sourceMin} to ${agg.sourceMax}`]]))}
    ${sec("n-frame", "Canonical frame", kv([["Type", fr.type], ["Origin mode", fr.origin_mode], ["Primary checkpoint", fr.primary_checkpoint], ["Origin", fr.origin], ["Forward", fr.forward], ["Up", fr.up], ["Lateral", fr.lateral],
      ["Checkpoint midpoint (xz)", fr.checkpoint_midpoint_xz], ["Segment midpoint (xz)", fr.segment_midpoint_xz], ["Checkpoint position (m)", fr.primary_checkpoint_position_m], ["Checkpoint offset (m)", fr.primary_checkpoint_offset_from_midpoint_m],
      ["Segment midpoint distance (m)", fr.segment_midpoint_distance_m], ["Segment length (m)", fr.segment_length_m]]) +
      (Array.isArray(fr.basis) ? `<table class="tbl"><tr><th>Basis</th><th>Forward</th><th>Up</th><th>Lateral</th></tr>${fr.basis.map((r, i) => `<tr><td>${"xyz"[i]}</td>${r.map((v) => `<td>${fmtNum(v, 4)}</td>`).join("")}</tr>`).join("")}</table><p class="hint">canonical = basisᵀ × (world − origin)</p>` : ""))}
    ${sec("n-slice", `Slices and cuts (${(seg.slices || []).length})`, `<table class="tbl"><tr><th>Checkpoints</th><th>t</th><th>Length</th><th>Cells</th></tr>${(seg.slices || []).map((s) => `<tr><td>${esc(s.from_cp)} → ${esc(s.to_cp)} ${esc(s.kind ?? "")}</td><td>${fmtNum(s.t_start, 2)} to ${fmtNum(s.t_end, 2)}</td><td>${metres(s.length_m)}</td><td>${s.cells_count ?? "—"}</td></tr>`).join("")}</table>` +
      kv([["Start mid (xz)", seg.start_mid], ["End mid (xz)", seg.end_mid], ["Start cut left", seg.start_cut?.left], ["Start cut right", seg.start_cut?.right], ["End cut left", seg.end_cut?.left], ["End cut right", seg.end_cut?.right]]))}
    ${sec("n-links", `All links (${ins.length + outs.length})`, `<div class="link-row"><span>In</span><div class="chips">${links(ins)}</div></div><div class="link-row"><span>Out</span><div class="chips">${links(outs)}</div></div>`)}
    ${sec("n-id", "Identity and routes", kv([["Node ID", node.node_id], ["Segment ID", node.segment_id], ["Routes", node.routes], ["Previous node", node.previous_node], ["Previous by route", node.previous_by_route], ["Progress by route", node.progress_by_route],
      ["Centroid (world)", node.centroid_world], ["Geometry status", node.geometry_status], ["g_i embedding", node.g_i ?? "not computed yet"]]))}`;
}

function edgeInspector(e) {
  const a = nodePos.get(e.source), b = nodePos.get(e.target);
  const wd = a && b ? [b[0] - a[0], b[1] - a[1], b[2] - a[2]] : null, occ = e.route_occurrences || [];
  return `${head(`Link ${e.source} → ${e.target}`, `${e.is_reverse ? "Reverse" : "Forward"}${e.split_flag ? ", at a split" : ""}${e.merge_flag ? ", at a merge" : ""}`)}
    <div class="i-actions">${actBtn("Fly here", "focus")}${actBtn(`Node ${e.source}`, "select-node", e.source)}${actBtn(`Node ${e.target}`, "select-node", e.target)}${actBtn("Copy JSON", "copy")}</div>
    ${facts([["Distance", wd ? num(Math.hypot(...wd)) : "—", "m"], ["Climb", wd ? num(wd[1]) : "—", "m"], ["Progress", pct(e.delta_progress)]])}
    ${sec("e-delta", "Delta features", kv([["delta_xyz (stored)", e.delta_xyz], ["|delta_xyz|", e.delta_xyz ? Math.hypot(...e.delta_xyz) : null], ["World delta", wd], ["delta_progress", e.delta_progress], ["By route", e.delta_progress_by_route]]) + `<p class="hint">The stored delta is in the source node's canonical frame. The world delta is measured between node centroids.</p>`)}
    ${sec("e-flags", "Flags", kv([["Reverse", e.is_reverse], ["Reverse of", e.reverse_of], ["Closes a cycle", e.is_cycle], ["Physical cycle", e.physical_is_cycle], ["Cycle scope", e.cycle_scope], ["Split", e.split_flag], ["Merge", e.merge_flag], ["Closing by route", e.route_closing_by_route]]))}
    ${sec("e-occ", `Route occurrences (${occ.length})`, occ.length ? `<table class="tbl"><tr><th>Route</th><th>Occurrence</th><th>Progress</th></tr>${occ.slice(0, 24).map((o) => `<tr><td>${esc(o.route_id)}</td><td>${esc(o.occurrence)}</td><td>${fmtNum(o.delta_progress, 6)}</td></tr>`).join("")}</table>${occ.length > 24 ? `<p class="hint">${occ.length - 24} more not shown</p>` : ""}` : `<p class="hint">None recorded.</p>`)}
    ${sec("e-id", "Identity", kv([["Edge ID", e.edge_id], ["Routes", e.routes], ["KMP edges", e.kmp_edges ? JSON.stringify(e.kmp_edges) : null], ["Source centroid", a], ["Target centroid", b], ["Source checkpoint", nodeById.get(e.source)?.primary_checkpoint], ["Target checkpoint", nodeById.get(e.target)?.primary_checkpoint]]))}`;
}

function pointInspector(idx) {
  const p = pointInspectorData(idx);
  return `${head(p.collisionName, `Point ${fmtInt(idx)}${p.node ? ` in node ${p.node.node_id}` : ""}`)}
    <div class="i-actions">${actBtn("Fly here", "focus")}${p.node ? actBtn(`Node ${p.node.node_id}`, "select-node", p.node.node_id) : ""}${p.node ? actBtn("Show slice cells", "toggle-cuts") : ""}</div>
    ${block("Coordinates", `<table class="tbl"><tr><th></th><th>World (m)</th><th>Canonical (m)</th><th>Normalized</th></tr>${[0, 1, 2].map((k) => `<tr><td>${"xyz"[k]}</td><td>${fmtNum(p.world[k], 3)}</td><td>${fmtNum(p.canonical[k], 3)}</td><td>${p.normalized ? fmtNum(p.normalized[k], 5) : "—"}</td></tr>`).join("")}</table>`)}
    ${sec("p-id", "Point", kv([["Global index", p.index], ["Index in segment", p.indexInSegment], ["Segment", p.segmentId], ["Collision type", `${p.code}, ${p.collisionName}`], ["Source triangle", p.sourceTri], ["To segment origin (m)", p.distOrigin], ["To segment centroid (m)", p.distCentroid], ["Segment origin", p.origin], ["Segment centroid", p.centroid], ["Scales", state.detail.normalization?.scales]]))}
    ${sec("p-tri", "Source triangle", p.tri ? kv([["Mesh row", p.tri.row], ["Collision type", `${p.tri.code}, ${p.tri.name}`], ["Area (m²)", p.tri.area], ["Centroid", p.tri.centroid], ["Vertex 0", p.tri.verts[0]], ["Vertex 1", p.tri.verts[1]], ["Vertex 2", p.tri.verts[2]]]) : `<p class="hint">No mesh triangle matches this source index.</p>`)}`;
}
function checkpointInspector(cp) {
  const edges = (state.checkpoints?.checkpoint_edges || []).filter((e) => e.from_cp === cp.index || e.to_cp === cp.index);
  const has = (v) => v !== null && v !== undefined;
  const near = sortedNodes.filter((n) => n.primary_checkpoint === cp.index).map((n) => n.node_id);
  return `${head(`Checkpoint ${cp.index}`, cpType(cp))}
    <div class="i-actions">${actBtn("Fly here", "focus")}${has(cp.prev) ? actBtn(`Previous, ${cp.prev}`, "select-checkpoint", cp.prev) : ""}${has(cp.next) ? actBtn(`Next, ${cp.next}`, "select-checkpoint", cp.next) : ""}</div>
    ${facts([["Width", num(cp.width), "m"], ["Group", String(cp.group ?? "—")], ["Key number", String(cp.key_number ?? "—")]])}
    ${near.length ? block("Nodes framed by this checkpoint", `<div class="chips">${near.map((id) => chip(id, "select-node", id)).join("")}</div>`) : ""}
    ${sec("c-pos", "Position", kv([["Left (xz)", cp.left], ["Right (xz)", cp.right], ["Centre (xz)", cp.center], ["Left (3D)", cp.left_3d], ["Right (3D)", cp.right_3d], ["Centre (3D)", cp.center_3d], ["Height taken from", prettyName(cp.center_y_source)], ["Raw type", cp.type_raw]]))}
    ${sec("c-edges", `Checkpoint links (${edges.length})`, edges.length ? kv(edges.map((e) => [`${e.from_cp} → ${e.to_cp}`, `${prettyName(e.kind)}, group ${e.from_group} → ${e.to_group}`])) : `<p class="hint">None.</p>`)}`;
}
function triangleInspector(tri) {
  const pos = state.mesh.sections.positions.data;
  const verts = [0, 1, 2].map((v) => [0, 1, 2].map((k) => pos[(tri * 3 + v) * 3 + k]));
  const src = state.mesh.sections.source_index.data[tri], code = state.mesh.sections.collision.data[tri];
  return `${head(collisionName(code), `Triangle ${src}, not sampled by any node`)}
    <div class="i-actions">${actBtn("Fly here", "focus")}</div>
    ${kv([["Mesh row", tri], ["Source index", src], ["Collision type", code], ["Area (m²)", triArea(...verts)], ["Vertex 0", verts[0]], ["Vertex 1", verts[1]], ["Vertex 2", verts[2]]])}`;
}
function renderInspector() {
  if (!state.detail) return;
  const s = state.selected;
  $("#inspector").innerHTML = !s ? trackInspector()
    : s.type === "node" ? nodeInspector(nodeById.get(s.node_id))
    : s.type === "edge" ? edgeInspector(s.edge)
    : s.type === "point" ? pointInspector(s.index)
    : s.type === "checkpoint" ? checkpointInspector(s.cp)
    : s.type === "triangle" ? triangleInspector(s.tri)
    : `${head("Start position", `Player ${s.start?.player_index ?? "—"}`)}${kv([["Index", s.start?.index], ["Position", s.start?.position], ["Rotation", s.start?.rotation]])}`;
}
function showTab(name) {
  for (const t of ["inspect", "tune", "compare"]) {
    $(`#tab-${t}`).setAttribute("aria-selected", t === name);
    $(`#tab-${t}`).tabIndex = t === name ? 0 : -1;
    $(`#panel-${t}`).hidden = t !== name;
  }
}

/* ============================================================
   Layers and colour key
============================================================ */
const LAYER_DEFS = [
  ["mesh", "Surface", "KCL collision mesh"], ["points", "Points", "Sampled point cloud"], ["graph", "Nodes", "One node per segment"], ["edges", "Links", "Graph edges between nodes"],
  ["checkpoints", "Checkpoints", "KMP checkpoints and start positions"], ["routes", "Routes", "Enumerated race routes"], ["cuts", "Cuts", "Segment boundaries; slice cells for the selected node"], ["frames", "Axes", "Canonical frame of every segment"], ["grid", "Grid", "Ground grid"],
];
function toggleLayer(key) {
  layers[key] = !layers[key];
  // links are drawn between nodes, so turning them on brings the nodes back
  if (key === "edges" && layers.edges && !layers.graph) layers.graph = true;
  applyLayers();
  if (key === "cuts" || key === "frames") { applyAllHighlights(); if (state.selected) renderInspector(); }
}
function buildLayerToggles() {
  $("#layerToggles").innerHTML = LAYER_DEFS.map(([k, label, tip], i) => `<button data-layer="${k}" title="${esc(tip)} (${i + 1})">${label}</button>`).join("");
  $("#layerToggles").addEventListener("click", (e) => { const b = e.target.closest("[data-layer]"); if (b) toggleLayer(b.dataset.layer); });
}
function syncLayerToggles() {
  document.querySelectorAll("[data-layer]").forEach((b) => b.setAttribute("aria-pressed", !!layers[b.dataset.layer] && (b.dataset.layer !== "edges" || layers.graph)));
}

const LEGEND_TABS = [["mesh", "Surface"], ["points", "Points"], ["graph", "Nodes"]];
const LEGEND_SELECT = { mesh: "#meshColorMode", points: "#pointColorMode", graph: "#nodeColorMode" };
function renderLegend() {
  if (!state.mesh) return;
  const tab = state.legendTab;
  $("#legendTabs").innerHTML = LEGEND_TABS.map(([k, l]) => `<button data-tab="${k}" aria-pressed="${k === tab}">${l}</button>`).join("");
  for (const [k, id] of Object.entries(LEGEND_SELECT)) $(id).hidden = k !== tab;
  const mode = $(LEGEND_SELECT[tab]).value, host = $("#legendKey");
  const rampKey = (lo, hi) => `<div class="ramp" style="background:${RAMP_CSS}"></div><div class="ramp-ends"><span>${esc(lo)}</span><span>${esc(hi)}</span></div>`;
  if (mode === "collision") {
    const arr = (tab === "mesh" ? state.mesh : state.points).sections.collision.data;
    const counts = new Uint32Array(32);
    for (let i = 0; i < arr.length; i++) counts[arr[i] & 31]++;
    const hl = state.highlightCollision;
    const rows = [...counts].map((c, i) => [i, c]).filter(([i, c]) => c || i === hl);
    host.innerHTML = rows.map(([c, n]) => `<button class="k-row${hl >= 0 && hl !== c ? " off" : ""}" data-collision="${c}" aria-pressed="${hl === c}" title="Show only ${esc(collisionName(c))}"><i style="background:${COLLISION_COLORS[c]}"></i><span>${esc(collisionName(c))}</span><span class="c">${fmtInt(n)}</span></button>`).join("") +
      (hl >= 0 ? `<button class="k-clear" data-collision="${hl}">Show all types</button>` : "");
  } else if (mode === "height") {
    const b = (tab === "mesh" ? state.mesh : state.points).header.bounds;
    host.innerHTML = rampKey(metres(b.min[1], 0), metres(b.max[1], 0));
  } else if (mode === "progress") host.innerHTML = rampKey("Start", "End of lap");
  else if (mode === "length") { const [a, b] = nodeBaseRange((n) => n.features?.segment_length); host.innerHTML = rampKey(metres(a), metres(b)); }
  else if (mode === "items") host.innerHTML = rampKey("None", `${Math.max(1, ...sortedNodes.map((n) => n.features?.item_box_count || 0))} boxes`);
  else if (mode === "kind") host.innerHTML = [["plain", "Plain"], ["split", "Split"], ["merge", "Merge"], ["both", "Split and merge"]].map(([k, l]) => `<div class="k-row"><i style="background:${KIND_COLORS[k]}"></i><span>${l}</span></div>`).join("");
  else host.innerHTML = `<p class="hint" style="padding:0 6px 4px">Each source triangle gets its own colour.</p>`;
}

/* ============================================================
   Pipeline stages
============================================================ */
const STAGE_NAMES = { inputs: "Inputs", kcl: "Collision mesh", checkpoints: "Checkpoints", routes: "Routes", subdivision: "Subdivision", clipping: "Clipping", sampling: "Point sampling", frames: "Local frames", graph: "Graph", normalization: "Normalization" };
const STAGE_TUNE = { kcl: "Geometry", routes: "Routes", subdivision: "Subdivision", clipping: "Geometry", sampling: "Sampling", frames: "Canonical graph", graph: "Canonical graph", normalization: "Canonical graph" };
const only = (...on) => Object.fromEntries(Object.keys(DEFAULT_LAYERS).map((k) => [k, on.includes(k)]));
const STAGE_PRESETS = {
  inputs: only("mesh"), kcl: only("mesh"), checkpoints: only("mesh", "checkpoints"), routes: only("mesh", "checkpoints", "routes"),
  subdivision: only("mesh", "graph", "edges", "cuts"), clipping: only("mesh", "points", "cuts"), sampling: only("mesh", "points"),
  frames: only("graph", "edges", "frames"), graph: only("graph", "edges"), normalization: only("points", "graph", "edges"),
};
const STAGE_TIPS = { subdivision: "Select a node to see its exact slice cells.", clipping: "Select a node to see its exact slice cells.", frames: "Blue is forward, green is up, orange is lateral." };
function stageMetrics(s) {
  const routes = state.detail?.routes;
  if (s.id !== "routes" || !routes?.length) return s.metrics || [];
  return routes.flatMap((r) => [[`Route ${r.route_id}, ${prettyName(r.role)}`, `${fmtInt(r.total_length_m)} m`], ...(r.lap_cycle_length_m ? [["One lap", `${fmtInt(r.lap_cycle_length_m)} m`]] : []), ...(r.lap_repetitions ? [["Laps", r.lap_repetitions]] : [])]);
}
function renderStages() {
  const stages = state.steps?.stages || [];
  $("#stageList").innerHTML = `<li class="stage whole${state.stage ? "" : " active"}"><button data-stage="">Finished result</button></li>` + stages.map((s, i) => {
    const on = s.id === state.stage, warn = on && ["graph", "sampling", "clipping"].includes(s.id) ? warningsHtml(state.steps.warnings) : "";
    return `<li class="stage${on ? " active" : ""}"><button data-stage="${esc(s.id)}" aria-expanded="${on}"><span class="n">${i + 1}</span>${esc(STAGE_NAMES[s.id] || s.title)}</button>${on ? `
      <div class="stage-body"><p>${esc(s.description || "")}</p>${STAGE_TIPS[s.id] ? `<p class="hint">${STAGE_TIPS[s.id]}</p>` : ""}${warn}${kv(stageMetrics(s))}
      ${STAGE_TUNE[s.id] ? `<button class="btn" data-tune="${STAGE_TUNE[s.id]}">Tune these settings</button>` : ""}<p class="mod">${esc(s.module || "")}</p></div>` : ""}</li>`;
  }).join("");
}
function selectStage(id) {
  state.stage = id && id !== state.stage ? id : null;
  Object.assign(layers, state.stage ? STAGE_PRESETS[state.stage] : DEFAULT_LAYERS);
  applyLayers(); applyAllHighlights();
  renderStages();
  $(`#stageList [data-stage="${state.stage || ""}"]`)?.focus({ preventScroll: true });
}

/* ============================================================
   Tune: hyperparameters, recompute and upload jobs
============================================================ */
const typesToDraft = (v) => (Array.isArray(v) ? v.join(", ") : typeof v === "string" ? v : "");
function buildConfigPanel() {
  const schema = state.configSchema; if (!schema) return;
  state.configDraft = structuredClone(state.currentConfig);
  const groups = [...new Set(schema.fields.map((f) => f.group))];
  $("#configFields").innerHTML = groups.map((g) => {
    const id = `g-${g}`; if (!openSecs.size && g === "Subdivision") openSecs.add(id);
    return sec(id, g === "Canonical graph" ? "Frames, graph and normalization" : g, schema.fields.filter((f) => f.group === g).map((f) => fieldHtml(f, state.configDraft[f.key])).join(""));
  }).join("");
  markConfigDirty();
}
function fieldHtml(f, v) {
  const id = `cfg-${f.key}`, lab = `<div class="lab"><label for="${id}">${esc(f.label)}</label><button class="was" data-revert="${f.key}" hidden></button></div>`;
  const help = f.help ? `<p class="help">${esc(f.help)}</p>` : "";
  let ctl;
  if (f.type === "bool") return `<div class="cfg" data-field="${f.key}"><div class="lab"><label class="check"><input id="${id}" type="checkbox" data-cfg="${f.key}" data-kind="bool" ${v ? "checked" : ""}>${esc(f.label)}</label><button class="was" data-revert="${f.key}" hidden></button></div>${help}</div>`;
  if (f.type === "select") ctl = `<select id="${id}" data-cfg="${f.key}" data-kind="select">${(f.options || []).map((o) => `<option value="${esc(o)}" ${o === v ? "selected" : ""}>${esc(o)}</option>`).join("")}</select>`;
  else if (f.type === "types") ctl = `<input id="${id}" type="text" data-cfg="${f.key}" data-kind="types" value="${esc(typesToDraft(v))}" placeholder="All types">`;
  else {
    const at = `data-cfg="${f.key}" min="${f.min}" max="${f.max}" value="${v ?? ""}"`;
    ctl = `<div class="cfg-range"><input type="range" data-kind="range" step="${f.step ?? 1}" ${at} aria-label="${esc(f.label)}"><input id="${id}" type="number" data-kind="number" step="${f.type === "int" ? 1 : "any"}" required ${at}></div>`;
  }
  return `<div class="cfg" data-field="${f.key}">${lab}${ctl}${help}</div>`;
}
function onConfigInput(e) {
  const el = e.target, key = el.dataset?.cfg; if (!key) return;
  const kind = el.dataset.kind;
  state.configDraft[key] = kind === "bool" ? el.checked : kind === "types" || kind === "select" ? el.value : el.value === "" ? null : parseFloat(el.value);
  if (kind === "range" || kind === "number") $("#configFields").querySelectorAll(`[data-cfg="${key}"]`).forEach((o) => { if (o !== el && el.value !== "") o.value = el.value; });
  markConfigDirty();
}
function configOverrides() {
  const out = {};
  const norm = (s) => [...String(s).matchAll(/\d+/g)].map((m) => Number(m[0])).sort((x, y) => x - y).join(",");
  for (const f of state.configSchema?.fields || []) {
    const cur = state.currentConfig?.[f.key], draft = state.configDraft?.[f.key];
    if (f.type === "types") { if (norm(typesToDraft(cur)) !== norm(typesToDraft(draft))) out[f.key] = typesToDraft(draft); }
    else if (f.type === "bool") { if (!!draft !== !!cur) out[f.key] = !!draft; }
    else if (typeof draft === "number" && typeof cur === "number") { if (Math.abs(draft - cur) > 1e-12) out[f.key] = draft; }
    else if (draft !== null && String(draft ?? "") !== String(cur ?? "")) out[f.key] = draft;
  }
  return out;
}
function markConfigDirty() {
  const ov = configOverrides(), n = Object.keys(ov).length;
  for (const f of state.configSchema?.fields || []) {
    const box = $(`[data-field="${f.key}"]`), was = box?.querySelector(".was"); if (!was) continue;
    const changed = f.key in ov || state.configDraft[f.key] === null && typeof state.currentConfig[f.key] === "number";
    box.classList.toggle("changed", changed); was.hidden = !changed;
    if (changed) { const c = state.currentConfig[f.key]; was.textContent = `Undo, was ${f.type === "bool" ? (c ? "on" : "off") : typesToDraft(c) || (f.type === "types" ? "all" : show(c))}`; }
  }
  const dens = state.configDraft?.sample_density_per_m2, exact = state.configDraft?.fps_candidate_cap === 0 && dens > 0;
  const capBox = $('[data-field="fps_candidate_cap"]'); let note = $("#capNote");
  if (exact && capBox) {
    if (!note) { note = document.createElement("div"); note.id = "capNote"; note.className = "warn-box cfg-note"; capBox.append(note); }
    note.textContent = dens > 50 ? "Exact sampling only works at 50 pts/m² or less. Lower the density or set a cap." : "With no cap, every point is generated before thinning. Large segments can use a lot of memory.";
  } else note?.remove();
  const invalid = [...$("#configFields").querySelectorAll("input")].some((i) => !i.validity.valid) || (exact && dens > 50);
  $("#tuneCount").hidden = !n; $("#tuneCount").textContent = n;
  $("#btnRecompute").textContent = state.jobTimer ? "Working" : n ? `Recompute with ${n} change${n > 1 ? "s" : ""}` : "Recompute track";
  $("#btnRecompute").disabled = !n || invalid || !!state.jobTimer;
  $("#btnConfigReset").disabled = !n && !invalid;
  $("#btnUpload").disabled = $("#btnUploadPop").disabled = !!state.jobTimer;
}

function pollJob(jobId, label, onDone) {
  clearInterval(state.jobTimer);
  let misses = 0, busy = false;
  const stop = () => { clearInterval(state.jobTimer); state.jobTimer = null; setJobStatus(""); markConfigDirty(); };
  state.jobTimer = setInterval(async () => {
    if (busy) return; busy = true;
    try {
      const job = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`); misses = 0;
      if (!state.jobTimer) return;
      if (job.status === "done") { stop(); await onDone(job.result || {}); }
      else if (job.status === "error") { stop(); log(`${label} failed. ${job.error}`, "err"); }
      else setJobStatus(label, `${String(job.stage).split(/[(:]/)[0].trim()}, ${Math.round(job.elapsed_s)} s`);
    } catch (err) {
      if (++misses >= 4) { stop(); log(`Lost contact with the server during "${label}". ${err.message}`, "err"); }
    } finally { busy = false; }
  }, 900);
  document.querySelectorAll(".notice.err").forEach((n) => n.remove());
  setJobStatus(label, "starting"); markConfigDirty();
}

async function startRecompute() {
  if (!state.entry || state.jobTimer) return;
  const overrides = configOverrides(); if (!Object.keys(overrides).length) return;
  if (state.configDraft.fps_candidate_cap === 0 && state.configDraft.sample_density_per_m2 > 0) {
    if (!(await ask("The candidate cap is 0, so every point is generated before thinning. Large segments can use a lot of memory."))) return;
  }
  const name = prettyName(state.entry.track);
  log(`Recomputing ${name}: ${Object.entries(overrides).map(([k, v]) => `${k} = ${v}`).join(", ")}`);
  $("#btnRecompute").disabled = true;
  try {
    const res = await fetchJson("/api/recompute", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dataset_id: state.entry.dataset_id, config: overrides }) });
    pollJob(res.job_id, `Recomputing ${name}`, async (result) => {
      log(`Recomputed ${name}: ${fmtInt(result.summary?.segments)} nodes, ${fmtInt(result.summary?.points)} points${result.normalized ? "" : ", not normalized"}`, "ok");
      await fetchTracks();
      await loadTrack(result.dataset_id, { diff: result.diff });
      showTab("compare");
    });
  } catch (err) { markConfigDirty(); log(`Recompute did not start. ${err.message}`, "err"); }
}
function ask(text) {
  const d = $("#confirmDialog"); $("#confirmText").textContent = text; d.returnValue = ""; d.showModal();
  return new Promise((ok) => d.addEventListener("close", () => ok(d.returnValue === "yes"), { once: true }));
}

async function handleUploadFile(file) {
  if (!file) return;
  const name = file.name || "track.szs";
  if (!/\.(szs|zip)$/i.test(name)) { log(`${name} is not a .szs or .zip file.`, "err"); return; }
  if (state.jobTimer) { log("Another job is running. Add this track when it finishes.", "err"); return; }
  closePopovers();
  setJobStatus(`Uploading ${name}`, `${(file.size / 1048576).toFixed(1)} MB`);
  try {
    const res = await fetchJson(`/api/upload-szs?filename=${encodeURIComponent(name)}`, {
      method: "POST", headers: { "X-Filename": encodeURIComponent(name), "Content-Type": "application/octet-stream" }, body: await file.arrayBuffer(),
    });
    pollJob(res.job_id, `Adding ${name}`, async (result) => {
      log(result.already_existed ? `${name} was already added, so the existing track was opened.` : `Added ${name}: ${fmtInt(result.summary?.segments)} nodes, ${fmtInt(result.summary?.points)} points`, "ok");
      await fetchTracks();
      await loadTrack(result.dataset_id);
      notice(result.already_existed ? `${name} was already added. Opened it.` : `Added ${prettyName(result.track)}`);
    });
  } catch (err) { setJobStatus(""); log(`Could not upload ${name}. ${err.message}`, "err"); }
}

/* ---------- compare ---------- */
function renderDiffPanel() {
  const diff = state.diff, on = !!diff && state.entry?.source === "recompute";
  $("#tab-compare").hidden = !on;
  if (!on) return;
  if (diff.error) { $("#diffBody").innerHTML = `<div class="err-box">The comparison failed. ${esc(diff.error)}</div>`; return; }
  const row = (label, k) => {
    const p = diff.parent[k], n = diff.new[k], d = typeof p === "number" && typeof n === "number" ? n - p : null;
    return `<tr><td>${label}</td><td>${fmtInt(p)}</td><td>${fmtInt(n)}</td><td class="${d ? "chg" : ""}">${d === null ? "—" : d ? (Math.abs(d) < 0.5 ? "<1" : `${d > 0 ? "+" : "−"}${fmtInt(Math.abs(d))}`) : "same"}</td></tr>`;
  };
  const dm = diff.displacement_m || {}, ov = Object.entries(state.detail.sidecar?.config_overrides || {});
  const parent = state.datasets.find((x) => x.dataset_id === diff.parent_dataset_id);
  $("#diffBody").innerHTML = `
    <div class="i-head"><h1>New and original</h1><p>${fmtInt(diff.matched_new)} of ${fmtInt(diff.new_nodes)} new nodes sit within ${metres(diff.threshold_m)} of an original node.</p></div>
    <div class="i-actions">${parent ? actBtn("Open original", "open-dataset", diff.parent_dataset_id) : ""}</div>
    ${ov.length ? block("Changed settings", kv(ov)) : ""}
    <div class="block"><table class="tbl"><tr><th></th><th>Original</th><th>New</th><th>Change</th></tr>
      ${row("Nodes", "segments")}${row("Points", "points")}${row("Links", "edges")}${row("Routes", "routes")}${row("Empty segments", "empty_segments")}${row("Area (m²)", "area_m2")}${row("Length (m)", "unique_length_m")}${row("Warnings", "warnings")}</table></div>
    ${block("How far nodes moved", kv([["Median", metres(dm.median, 2)], ["Mean", metres(dm.mean, 2)], ["90th percentile", metres(dm.p90, 2)], ["Furthest", metres(dm.max, 2)], ["Only in the new one", (diff.unmatched_new_ids || []).length], ["Only in the original", (diff.unmatched_parent_ids || []).length]]))}`;
}

/* ============================================================
   Track picker
============================================================ */
const GROUPS = [["recompute", "Recomputed"], ["custom", "Added from files"], ["baseline", "Baseline"]];
let pickCursor = -1;
function renderTitle() {
  const e = state.entry, s = e.summary || {};
  $("#trackName").textContent = prettyName(e.track) + (e.source === "recompute" ? " (recomputed)" : "");
  $("#trackFacts").innerHTML = [[s.segments, "nodes"], [s.points, "points"], [s.graph_edges, "links"], [s.kcl_triangles, "triangles"]].filter(([v]) => v != null).map(([v, l]) => `<span><b>${fmtInt(v)}</b> ${l}</span>`).join("");
}
function renderTrackList() {
  const q = $("#trackSearch").value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const match = (d) => { const s = `${prettyName(d.track)} ${d.dataset_id} ${d.original_filename || ""}`.toLowerCase(); return q.every((w) => s.includes(w)); };
  let html = "";
  for (const [src, label] of GROUPS) {
    const items = state.datasets.filter((d) => d.source === src && match(d));
    if (src === "recompute") items.sort((a, b) => String(b.created || "").localeCompare(String(a.created || "")));
    if (!items.length) continue;
    html += `<div class="t-group">${label}</div>` + items.map((d) => {
      const when = d.created ? new Date(d.created).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
      const sub = src === "recompute" ? when : src === "custom" ? [d.original_filename, when].filter(Boolean).join(", ") : "";
      return `<button class="t-row" role="option" tabindex="-1" aria-selected="${d.dataset_id === state.entry?.dataset_id}" data-id="${esc(d.dataset_id)}" title="${esc(d.dataset_id)}"><span class="n">${esc(prettyName(d.track))}</span><span class="f">${fmtInt(d.summary?.segments)} nodes</span>${sub ? `<span class="s">${esc(sub)}</span>` : ""}</button>`;
    }).join("");
  }
  $("#trackList").innerHTML = html || `<p class="hint" style="padding:12px 6px">No track matches “${esc($("#trackSearch").value)}”.</p>`;
  pickCursor = q.length ? 0 : -1; paintPick();
}
function paintPick() {
  const rows = [...document.querySelectorAll(".t-row")];
  rows.forEach((r, i) => r.classList.toggle("cursor", i === pickCursor));
  rows[pickCursor]?.scrollIntoView({ block: "nearest" });
}

/* ---------- popovers ---------- */
const POPS = { trackPop: "trackButton", displayPop: "btnDisplay", activityPop: "btnActivity", helpPop: "btnHelp" };
function closePopovers(except) {
  let closed = false;
  for (const [p, b] of Object.entries(POPS)) if (p !== except && !$(`#${p}`).hidden) { $(`#${p}`).hidden = true; $(`#${b}`).setAttribute("aria-expanded", "false"); closed = true; }
  return closed;
}
function togglePopover(p, open = $(`#${p}`).hidden) {
  closePopovers(p); $(`#${p}`).hidden = !open; $(`#${POPS[p]}`).setAttribute("aria-expanded", open);
  if (open && p === "trackPop") { const s = $("#trackSearch"); s.value = ""; renderTrackList(); s.focus(); document.querySelector('.t-row[aria-selected="true"]')?.scrollIntoView({ block: "center" }); }
}
function togglePanel(side) {
  const off = $("#app").classList.toggle(`no-${side}`);
  $(side === "left" ? "#btnLeft" : "#btnRight").setAttribute("aria-pressed", !off);
  store.set(`no-${side}`, off ? "1" : "");
}
function toggleAutoRotate() {
  controls.autoRotate = !controls.autoRotate; controls.autoRotateSpeed = 0.9;
  $("#btnAutoRotate").setAttribute("aria-pressed", controls.autoRotate);
  if (controls.autoRotate) stopTour();
}

/* ============================================================
   UI bindings
============================================================ */
function bindRange(id, fmt, onChange) {
  const el = $(id), out = $(`${id}Out`);
  el.addEventListener("input", () => { const v = parseFloat(el.value); out.textContent = fmt(v); onChange(v); });
}
function bindUi() {
  for (const [p, b] of Object.entries(POPS)) $(`#${b}`).addEventListener("click", () => togglePopover(p));
  document.addEventListener("pointerdown", (e) => { if (!e.target.closest(".popover") && !Object.values(POPS).some((b) => e.target.closest(`#${b}`))) closePopovers(); });

  $("#trackSearch").addEventListener("input", renderTrackList);
  $("#trackSearch").addEventListener("keydown", (e) => {
    const rows = document.querySelectorAll(".t-row");
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); pickCursor = clamp(pickCursor + (e.key === "ArrowDown" ? 1 : -1), 0, rows.length - 1); paintPick(); }
    else if (e.key === "Enter") rows[Math.max(0, pickCursor)]?.click();
  });
  $("#trackList").addEventListener("click", (e) => { const r = e.target.closest("[data-id]"); if (r) { closePopovers(); $("#trackButton").focus(); loadTrack(r.dataset.id); } });

  $("#stageList").addEventListener("click", (e) => {
    const t = e.target.closest("[data-tune]"), s = e.target.closest("[data-stage]");
    if (t) {
      if ($("#app").classList.contains("no-right")) togglePanel("right");
      showTab("tune");
      const box = $(`#configFields [data-sec="g-${t.dataset.tune}"]`); if (box) { box.open = true; box.scrollIntoView({ block: "start" }); }
    } else if (s) selectStage(s.dataset.stage);
  });

  buildLayerToggles();
  bindRange("#meshOpacity", (v) => v.toFixed(2), applyMeshOpacity);
  bindRange("#pointSize", (v) => `${v | 0}`, syncPointUniforms);
  bindRange("#pointOpacity", (v) => v.toFixed(2), syncPointUniforms);
  bindRange("#nodeRadius", (v) => `${v.toFixed(1)} m`, () => { layoutNodes(); updateMarkers(); if (state.diff) buildDiffGroup(); });
  bindRange("#edgeRadius", (v) => `${v.toFixed(1)} m`, layoutEdges);
  $("#meshWire").addEventListener("change", applyLayers);
  $("#pointStride").addEventListener("change", () => applyUiToScene(true));
  $("#showReverse").addEventListener("change", layoutEdges);
  $("#showArrows").addEventListener("change", applyLayers);
  $("#graphXray").addEventListener("change", (e) => {
    const on = e.target.checked;
    for (const m of [T.nodesMesh, T.edgesMesh, T.arrowsMesh]) if (m) { m.material.depthTest = !on; m.material.needsUpdate = true; }
  });
  $("#showHud").addEventListener("change", (e) => { $("#hud").hidden = !e.target.checked; });
  $("#showDiffOverlay").addEventListener("change", () => { buildDiffGroup(); layoutNodes(); applyLayers(); });

  $("#meshColorMode").addEventListener("change", () => { updateMeshBaseColors(); renderLegend(); });
  $("#pointColorMode").addEventListener("change", () => { updatePointColors(); renderLegend(); });
  $("#nodeColorMode").addEventListener("change", () => { layoutNodes(); renderLegend(); });
  $("#legendTabs").addEventListener("click", (e) => { const b = e.target.closest("[data-tab]"); if (b) { state.legendTab = b.dataset.tab; $("#legend").classList.remove("closed"); $("#legendToggle").setAttribute("aria-expanded", "true"); renderLegend(); } });
  $("#legendToggle").addEventListener("click", () => { const c = $("#legend").classList.toggle("closed"); $("#legendToggle").setAttribute("aria-expanded", !c); });
  $("#legendKey").addEventListener("click", (e) => {
    const b = e.target.closest("[data-collision]"); if (!b) return;
    const code = parseInt(b.dataset.collision, 10);
    state.highlightCollision = state.highlightCollision === code ? -1 : code;
    syncPointUniforms(); updateMeshColors(); renderLegend();
  });

  $("#btnResetView").addEventListener("click", () => resetView(false));
  $("#btnTopView").addEventListener("click", () => resetView(true));
  $("#btnFocusSel").addEventListener("click", focusSelection);
  $("#btnAutoRotate").addEventListener("click", toggleAutoRotate);
  $("#btnTour").addEventListener("click", () => (state.tour ? stopTour() : startTour()));
  $("#profileMetric").addEventListener("change", (e) => { profile.setMetric(e.target.value); updateReadout(); });
  $("#btnLeft").addEventListener("click", () => togglePanel("left"));
  $("#btnRight").addEventListener("click", () => togglePanel("right"));
  $("#btnTheme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

  const tabs = [...document.querySelectorAll("[role=tab]")];
  tabs.forEach((t) => {
    t.addEventListener("click", () => showTab(t.id.slice(4)));
    t.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      e.stopPropagation(); const vis = tabs.filter((x) => !x.hidden);
      const n = vis[(vis.indexOf(t) + (e.key === "ArrowRight" ? 1 : -1) + vis.length) % vis.length]; showTab(n.id.slice(4)); n.focus();
    });
  });
  document.addEventListener("toggle", (e) => { const id = e.target.dataset?.sec; if (id) { if (e.target.open) openSecs.add(id); else openSecs.delete(id); } }, true);

  $("#btnConfigReset").addEventListener("click", buildConfigPanel);
  $("#btnRecompute").addEventListener("click", startRecompute);
  $("#configFields").addEventListener("input", onConfigInput);
  $("#configFields").addEventListener("click", (e) => {
    const key = e.target.closest("[data-revert]")?.dataset.revert; if (!key) return;
    const v = state.currentConfig[key]; state.configDraft[key] = v;
    $("#configFields").querySelectorAll(`[data-cfg="${key}"]`).forEach((o) => { if (o.type === "checkbox") o.checked = !!v; else o.value = o.dataset.kind === "types" ? typesToDraft(v) : v ?? ""; });
    markConfigDirty();
  });

  for (const b of ["#btnUpload", "#btnUploadPop"]) $(b).addEventListener("click", () => $("#fileInput").click());
  $("#fileInput").addEventListener("change", (e) => { handleUploadFile(e.target.files?.[0]); e.target.value = ""; });
  const overlay = $("#dropOverlay");
  window.addEventListener("dragenter", (e) => { if (e.dataTransfer?.types?.includes("Files")) { e.preventDefault(); overlay.hidden = false; } });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("dragleave", (e) => { if (!e.relatedTarget) overlay.hidden = true; });
  window.addEventListener("drop", (e) => { e.preventDefault(); overlay.hidden = true; handleUploadFile(e.dataTransfer?.files?.[0]); });

  $("#right").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-action]"); if (!b) return;
    const a = b.dataset.action, v = parseInt(b.dataset.val || "", 10);
    if (a === "select-node") pinNodeById(v);
    else if (a === "select-edge") pinEdgeById(v);
    else if (a === "select-checkpoint") pinCheckpoint(v);
    else if (a === "step") stepNode(v);
    else if (a === "clear") clearSelection();
    else if (a === "focus") focusSelection();
    else if (a === "open-dataset") loadTrack(b.dataset.val);
    else if (a === "toggle-cuts") {
      const s = state.selected;
      if (s?.type === "point") { layers.cuts = true; pinNodeById(nodeForRow(state.points.sections.segment.data[s.index])?.node_id); }
      else layers.cuts = !layers.cuts;
      applyLayers(); applyAllHighlights(); renderInspector();
    } else if (a === "copy") {
      const s = state.selected, obj = s?.type === "node" ? { node: nodeById.get(s.node_id), segment: segById.get(nodeById.get(s.node_id)?.segment_id) } : s?.edge;
      try { await navigator.clipboard.writeText(JSON.stringify(obj, null, 2)); b.textContent = "Copied"; setTimeout(() => { b.textContent = "Copy JSON"; }, 1500); }
      catch { log("The browser blocked copying. Open the tool on localhost or over HTTPS to allow it.", "err"); }
    }
  });

  window.addEventListener("keydown", (e) => {
    const tag = (e.target?.tagName || "").toLowerCase();
    if ($("#confirmDialog").open) return;
    if (e.key === "Escape") {
      if (closePopovers()) return;
      if (tag === "input" || tag === "select") { e.target.blur(); return; }
      if (state.tour) stopTour(); else clearSelection();
      return;
    }
    if (tag === "input" || tag === "select" || tag === "textarea" || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === " " && (tag === "button" || tag === "summary")) return;
    if (k === "f") focusSelection();
    else if (k === "r") resetView(false);
    else if (k === "t") resetView(true);
    else if (k === "l") { if (state.tour) stopTour(); else startTour(); }
    else if (k === " ") { e.preventDefault(); toggleAutoRotate(); }
    else if (k === "/") { e.preventDefault(); togglePopover("trackPop", true); }
    else if (k === "[") togglePanel("left");
    else if (k === "]") togglePanel("right");
    else if (k === "arrowright" || k === "arrowleft") { e.preventDefault(); stepNode(k === "arrowright" ? 1 : -1); }
    else if (/^[1-9]$/.test(k)) toggleLayer(LAYER_DEFS[k - 1][0]);
    else if (k === "delete" || k === "backspace") clearSelection();
  });
}

/* ============================================================
   Init
============================================================ */
pickRT = new THREE.WebGLRenderTarget(2, 2, { depthBuffer: true });
window.__kgtviz = { state, T, layers, THREE, scene, camera, renderer, controls,
  nodePos, nodeById, segById, segRowById,
  getSortedNodes: () => sortedNodes, getForwardEdges: () => forwardEdges,
  pointWorld, focusSelection, resetView, loadTrack: (id) => loadTrack(id), pinNodeById };
if (innerWidth <= 900 || store.get("no-left")) togglePanel("left");
if (store.get("no-right")) togglePanel("right");
if (wrap.clientWidth < 640) { $("#legend").classList.add("closed"); $("#legendToggle").setAttribute("aria-expanded", "false"); }
new ResizeObserver(() => $("#viewport").style.setProperty("--bar", `${$("#layerBar").offsetHeight}px`)).observe($("#layerBar"));
bindUi();
resize();
animate();
(async function init() {
  showLoading("Loading the track list");
  try {
    await fetchTracks();
    const wanted = decodeURIComponent(location.hash.slice(1));
    const pick = state.datasets.find((d) => d.dataset_id === wanted) || state.datasets.find((d) => d.dataset_id === "baseline:Comet_Starway")
      || state.datasets.find((d) => d.source === "baseline") || state.datasets[0];
    if (!pick) { hideLoading(); $("#inspector").innerHTML = `<div class="i-head"><h1>No tracks yet</h1><p>Drop a .szs file anywhere, or use Add track.</p></div>`; return; }
    await loadTrack(pick.dataset_id);
  } catch (err) {
    hideLoading();
    $("#inspector").innerHTML = `<div class="err-box">Could not reach the server. ${esc(err.message)}\n\nStart it from the repository root:\npython3 viz/server.py --port 5173</div>`;
  }
})();

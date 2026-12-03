// Performance instrumentation for the viewer.
// - ?debug=1 shows an overlay: animation ticks and rendered frames per second, frame times, GPU time per rendered
//   frame, drawn splats (Spark's count after LoD and sorting), canvas size and the loaded parts.
// - ?bench=LABEL runs a scripted measurement: stand still, fly along the capture route at a fixed speed, stand still
//   again. The path is a function of time, not of frames, so a slow device covers the same route as a fast one and
//   runs can be compared. The result goes to POST /bench (viewer/tools/perf_server.py) and to window.viewerBench.
//   ?bstill= and ?bt= set the seconds of the still and moving phases (defaults 6 and 20), ?bspeed= the speed in m/s.
// Ticks and rendered frames are counted separately because the viewer only renders when something changed.
import * as THREE from "three";

const CSS = `
.perf { position:fixed; right:12px; top:60px; z-index:12; pointer-events:none; white-space:pre; text-align:left;
  font:11px/1.35 ui-monospace,Menlo,Consolas,monospace; color:#d8f5c0; background:rgba(10,12,10,.72);
  border:1px solid rgba(255,255,255,.14); border-radius:8px; padding:6px 8px; max-width:calc(100vw - 24px); overflow:hidden; }
@media (max-width: 700px) { .perf { right:auto; top:auto; left:12px; bottom:calc(70px + env(safe-area-inset-bottom)); } } /* clear of the panel on a phone */
`;
const BENCH_SPEED = 1.5;       // m/s, the viewer's default walking speed (?bspeed= sets it; the owner tests at 6)
const LOOK_AHEAD_M = 2;        // the bench camera looks at the point this far ahead on the route
const SWEEP_DEG = 40;          // and sweeps its yaw this far to each side,
const SWEEP_PERIOD_S = 8;      // once per this many seconds, so that turning is measured as well as walking
const SERIES_BUCKET_S = 5;

const pct = (sorted, p) => (sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))] : 0);
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
const r1 = (v) => Math.round(v * 10) / 10;

// Statistics of one stretch of time (a bench phase, a series bucket, or the overlay's last half second).
class Window {
  constructor() { this.reset(performance.now()); }
  reset(now) { this.t0 = now; this.ticks = 0; this.renders = 0; this.dts = []; this.cpu = []; this.gpu = []; this.splats = []; this.mpx = []; this.steps = {}; }
  step(name, ms) { const s = (this.steps[name] ??= { n: 0, ms: 0, max: 0 }); s.n++; s.ms += ms; s.max = Math.max(s.max, ms); }
  summary(now) {
    const dur = Math.max(1e-3, (now - this.t0) / 1000), d = [...this.dts].sort((a, b) => a - b);
    return { dur: r1(dur), tickFps: r1(this.ticks / dur), renderFps: r1(this.renders / dur),
      dtP50: r1(pct(d, 0.5)), dtP95: r1(pct(d, 0.95)), dtP99: r1(pct(d, 0.99)), dtMax: r1(d[d.length - 1] ?? 0),
      cpuMs: r1(mean(this.cpu)), gpuMs: this.gpu.length ? r1(mean(this.gpu)) : null, gpuN: this.gpu.length,
      splats: Math.round(mean(this.splats)), mpx: +mean(this.mpx).toFixed(2),
      steps: Object.fromEntries(Object.entries(this.steps).map(([k, v]) => [k, { n: v.n, avg: r1(v.ms / v.n), max: r1(v.max) }])) };
  }
}

export class Perf {
  constructor({ renderer, spark, camera, params, frames, build, getParts, getMeta }) {
    Object.assign(this, { renderer, spark, camera, frames, build, getParts, getMeta });
    this.debug = params.get("debug") === "1";
    this.benchLabel = params.get("bench");
    this.query = params.toString();
    this.windows = [];                       // every active Window receives each sample
    this.lastTick = 0; this.tickStart = 0;
    const gl = renderer.getContext();
    // GPU time separates fill-rate cost from main-thread cost; without the extension only the tick interval is known.
    this.gl = gl; this.timerExt = gl.getExtension("EXT_disjoint_timer_query_webgl2"); this.pending = []; this.activeQuery = null;
    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    this.gpuName = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : "";
    // ?sp=name:value,... sets numeric SparkRenderer properties (maxStdDev, coneFoveate, ...) for tuning runs.
    for (const kv of (params.get("sp") ?? "").split(",")) { const [k, v] = kv.split(":"); if (k && k in spark && isFinite(+v)) spark[k] = +v; }
    if (this.debug || this.benchLabel) this._instrumentSpark();
    if (this.debug) this._initOverlay();
    if (this.benchLabel) this._initBench(params);
  }

  // Call at the start of every animation tick.
  tick() {
    const now = performance.now();
    if (this.lastTick) { const dt = now - this.lastTick; for (const w of this.windows) { w.ticks++; w.dts.push(dt); } }
    this.lastTick = this.tickStart = now;
    this._pollQueries();
    if (this.bench) this._benchTick(now);
    if (this.overlay && now - this.overlayWin.t0 >= 500) this._drawOverlay(now);
  }

  // Renders one frame and measures it.
  render(scene, camera) {
    const gl = this.gl, ext = this.timerExt;
    let q = null;
    if (ext && !this.activeQuery && this.pending.length < 8) { q = gl.createQuery(); gl.beginQuery(ext.TIME_ELAPSED_EXT, q); this.activeQuery = q; }
    this.renderer.render(scene, camera);
    if (q) { gl.endQuery(ext.TIME_ELAPSED_EXT); this.activeQuery = null; this.pending.push(q); }
    const cpu = performance.now() - this.tickStart, n = this.spark.activeSplats, c = this.renderer.domElement, mpx = (c.width * c.height) / 1e6;
    for (const w of this.windows) { w.renders++; w.cpu.push(cpu); w.splats.push(n); w.mpx.push(mpx); }
  }

  _pollQueries() {
    const gl = this.gl, ext = this.timerExt;
    while (this.pending.length && gl.getQueryParameter(this.pending[0], gl.QUERY_RESULT_AVAILABLE)) {
      const q = this.pending.shift();
      // A disjoint event (e.g. the GPU was throttled or the context switched) makes the measured time meaningless.
      if (!gl.getParameter(ext.GPU_DISJOINT_EXT)) { const ms = gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6; for (const w of this.windows) w.gpu.push(ms); }
      gl.deleteQuery(q);
    }
  }

  // Times Spark's asynchronous steps (none of them runs inside our tick) and the main thread's long tasks, to tell
  // which of them a stutter belongs to. "generate" rewrites every splat for a new view, "readback" fetches their depths
  // from the GPU, "sort" orders them in a worker, and "lod" picks the splats to draw for the current position.
  _instrumentSpark() {
    const spark = this.spark, note = (name, ms) => { for (const w of this.windows) w.step(name, ms); };
    const timed = (name, obj, key) => { const f = obj[key]; obj[key] = async function (...a) { const t = performance.now(); try { return await f.apply(this, a); } finally { note(name, performance.now() - t); } }; };
    timed("readback", spark, "readbackDepth"); timed("lod", spark, "updateLodInstances");
    const drive = spark.driveSort;
    spark.driveSort = async function (...a) { const was = this.sorting, t = performance.now(); try { return await drive.apply(this, a); } finally { if (!was && performance.now() - t > 1) note("sort", performance.now() - t); } };
    const upd = spark.updateInternal;
    spark.updateInternal = function (...a) { const cur = this.current, t = performance.now(), p = upd.apply(this, a); if (this.current !== cur) note("generate", performance.now() - t); return p; };
    try { new PerformanceObserver((l) => { for (const e of l.getEntries()) note("longtask", e.duration); }).observe({ type: "longtask" }); } catch { /* not supported */ }
  }

  _addWindow() { const w = new Window(); this.windows.push(w); return w; }

  info() {
    const c = this.renderer.domElement, parts = this.getParts();
    return { build: this.build, quality: this.frames.quality, fpsCap: this.frames.fps, sortMs: this.spark.minSortIntervalMs, traverseMs: r1(this.spark.lastTraverseTime), moveRatio: this.frames.moveRatio, nominalMs: r1(this.frames.nominal), dpr: r1(devicePixelRatio), pixelRatio: +this.renderer.getPixelRatio().toFixed(3), canvas: [c.width, c.height],
      css: [innerWidth, innerHeight], loaded: parts.reduce((a, p) => a + (p.state === 2 ? p.n : 0), 0),
      parts: parts.map((p) => p.state).join(""), lodTarget: (this.spark.lodSplatCount ?? this.spark.defaultSplatTarget()) * this.spark.lodSplatScale };
  }

  _initOverlay() {
    const style = document.createElement("style"); style.textContent = CSS; document.head.appendChild(style);
    this.overlay = document.createElement("div"); this.overlay.className = "perf"; document.body.appendChild(this.overlay);
    this.overlayWin = this._addWindow();
  }

  _drawOverlay(now) {
    const s = this.overlayWin.summary(now), i = this.info();
    this.overlayWin.reset(now);
    const M = (n) => `${(n / 1e6).toFixed(2)}M`;
    this.overlay.textContent = [
      `build ${i.build}  q ${i.quality}${this.bench ? `  bench ${this.bench.phase}` : ""}`,
      `tick ${s.tickFps.toFixed(0)}/s  render ${s.renderFps.toFixed(0)}/s`,
      `dt ${s.dtP50} ms  p95 ${s.dtP95}  max ${s.dtMax}`,
      `cpu ${s.cpuMs} ms  gpu ${s.gpuMs ?? "n/a"} ms`,
      `splats ${M(this.spark.activeSplats)} / ${M(i.loaded)}  (LoD ${M(i.lodTarget)})`,
      ...Object.entries(s.steps).map(([k, v]) => `${k.padEnd(8)} ${String(v.n * 2).padStart(3)}/s  ${v.avg} ms  max ${v.max}`),
      `canvas ${i.canvas[0]}x${i.canvas[1]}  ratio ${i.pixelRatio} (dpr ${i.dpr})`,
      `moving: ratio ${this.frames.moveRatio}  cap ${i.fpsCap || "-"} fps`,
      `parts ${i.parts}`,
    ].join("\n");
  }

  // ---- bench ----
  _initBench(params) {
    const num = (k, d) => { const v = parseFloat(params.get(k)); return v >= 0 ? v : d; };
    this.bench = { phase: "load", still: num("bstill", 6), move: num("bt", 20), speed: num("bspeed", BENCH_SPEED), phases: [], series: [], t0: 0, stableSince: 0, lastSplats: -1,
      win: null, bucket: null, route: null };
    // A phone would dim and lock its screen during a long run; the wake lock needs a secure context (localhost is one).
    navigator.wakeLock?.request("screen").catch(() => {});
  }

  _route() {
    const wps = this.getMeta().waypoints, pts = wps.map((w) => new THREE.Vector3().fromArray(w.pos)), cum = [0];
    for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + pts[i].distanceTo(pts[i - 1]));
    const len = cum[cum.length - 1];
    const at = (s, out) => {
      // Go back and forth along the route, so a long run on a short route never leaves the model.
      s = len > 0 ? s % (2 * len) : 0; if (s > len) s = 2 * len - s;
      let i = 1; while (i < cum.length - 1 && cum[i] < s) i++;
      const seg = cum[i] - cum[i - 1];
      return out.lerpVectors(pts[i - 1], pts[i] ?? pts[i - 1], seg > 0 ? (s - cum[i - 1]) / seg : 0);
    };
    return { len, at, a: new THREE.Vector3(), b: new THREE.Vector3(), e: new THREE.Euler(0, 0, 0, "YXZ") };
  }

  _benchPose(t) {
    const b = this.bench, r = b.route, s = b.speed * t, cam = this.camera;
    r.at(s, r.a); r.at(s + LOOK_AHEAD_M, r.b);
    cam.position.copy(r.a);
    const d = r.b.sub(r.a); d.y = 0;
    const yaw = (d.lengthSq() > 1e-6 ? Math.atan2(-d.x, -d.z) : 0) + THREE.MathUtils.degToRad(SWEEP_DEG) * Math.sin((2 * Math.PI * t) / SWEEP_PERIOD_S);
    cam.quaternion.setFromEuler(r.e.set(0, yaw, 0));
  }

  _benchNext(now, phase) {
    const b = this.bench;
    if (b.win) { b.phases.push({ name: b.phase, wall: b.wall, ...b.win.summary(now) }); b.win.reset(now); }
    else { b.win = this._addWindow(); b.bucket = this._addWindow(); b.runStart = now; }
    b.phase = phase; b.t0 = now; b.wall = Date.now(); // wall-clock start, to line the phase up with nvidia-smi or adb logs
  }

  _benchTick(now) {
    const b = this.bench;
    if (b.phase === "done") return;
    if (b.phase === "load") {
      // Start when every part that will load has loaded and Spark's drawn splat count has been steady for 3 s
      // (the LoD tree is built after the file arrives, and the first frames draw a growing subset).
      const parts = this.getParts(), n = this.spark.activeSplats;
      const ready = parts.length && !parts.some((p) => p.state === 1) && parts.some((p) => p.state === 2) && n > 0;
      if (!ready || Math.abs(n - b.lastSplats) > 0.01 * n) { b.stableSince = now; b.lastSplats = n; }
      if (now - b.stableSince < 3000) return;
      b.route = this._route(); this._benchPose(0);
      this._benchNext(now, "still");
      return;
    }
    const t = (now - b.t0) / 1000;
    if (now - b.bucket.t0 >= SERIES_BUCKET_S * 1000) {
      const s = b.bucket.summary(now);
      b.series.push({ t: Math.round((now - b.runStart) / 1000), phase: b.phase, tickFps: s.tickFps, renderFps: s.renderFps, dtP95: s.dtP95, gpuMs: s.gpuMs, splats: s.splats });
      b.bucket.reset(now);
    }
    if (b.phase === "still" && t >= b.still) this._benchNext(now, b.move > 0 ? "move" : "settle");
    else if (b.phase === "move") { if (t >= b.move) { this._benchPose(b.move); this._benchNext(now, "settle"); } else this._benchPose(t); }
    else if (b.phase === "settle" && t >= b.still) { this._benchNext(now, "done"); this._benchDone(); }
  }

  _benchDone() {
    const b = this.bench;
    const rec = { label: this.benchLabel, scene: this.getMeta().id, query: this.query, gpu: this.gpuName, ...this.info(), phases: b.phases, series: b.series };
    window.viewerBench = rec;
    console.log("bench", JSON.stringify(rec));
    fetch("bench", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(rec) }).catch(() => {});
  }
}

// Decides when a frame is rendered and how large it is. The viewer used to render every animation tick at full
// resolution, which kept the GPU busy while nothing changed (a hot phone, a desktop GPU at 100 %).
// - Render on demand: a frame is drawn only when the camera or its projection changed, when the page invalidated the
//   picture (resize, scene, part, sky), or when Spark has new data to show (its `dirty` flag: a finished sort or LoD
//   update). A still view costs no GPU work at all.
// - Frame-rate cap: while moving, at most `fps` frames per second. A GPU that is never saturated stays cooler, and
//   Spark's depth readback (below) waits behind every queued frame.
// - Resolution: a lower pixel ratio while the camera moves, the full one for the frame that stays on screen after it
//   stops. Motion hides the difference, and the sharp frame is drawn once.
// - Depth readback at the start of a tick: Spark sorts splats on the CPU from depths it reads back from the GPU.
//   Reading right after a frame was submitted blocks the main thread until the GPU has finished that frame; at the
//   start of a tick the previous frame is normally done.
// Quality presets (?q=perf|default|high, the panel's selector) choose the numbers; ?fps=, ?pr=, ?lodn=, ?sortms= override
// single values and ?always=1 restores rendering every tick, for comparisons. ?lodms= sets the LoD interval.
import * as THREE from "three";

const STILL_MS = 250;      // the camera counts as still after this long without a change
const STEPS = [0.5, 0.75, 1, 1.25, 1.5, 2];      // pixel ratios the moving resolution steps through
const RETRY_MS = 60000;    // a step that overloaded the device is not tried again for this long
const HITCH = 3;           // a gap of this many frame intervals is a visible jump in the motion (a stutter)
const HITCH_SECONDS = 2;   // seconds with a stutter, among the last HITCH_WINDOW seconds of motion, that lower the cap
const HITCH_WINDOW = 5;
const HEAVY_LOSS = 0.25;   // share of the moving time lost to late frames above which a lower frame-rate cap is the better picture
const PRESETS = {
  // fps: cap while moving (0 = the display's refresh rate). min..move: range of the pixel ratio while moving; it starts at `start` and adapts.
  // still: pixel ratio of the frame that stays (one frame per stop, so the battery saver keeps it as sharp as standard:
  // at 1.5 the owner found it blurrier than standard). side: cap of the canvas' short side in pixels.
  // lod: Spark's LoD splat target in millions (null = Spark's default for the device). shrink: at the lowest ratio the
  // target may be lowered as well. sortMs: shortest time between sorts. lodMs: shortest time between LoD passes
  // while moving.
  // The touch numbers come from a Pixel 10 (PowerVR GPU, ~21 ms per million splats + ~14 ms per megapixel per frame):
  // 30 fps with a frame cost near 15 ms is even, and anything that saturates the GPU stutters. Standard and high
  // start at the display's rate all the same (the owner's choice: only the battery saver gives up frame rate from the
  // start), and _adapt lowers the cap to 60 and then 30 on a device that cannot keep up at the lowest resolution.
  // With Spark's LoD, power while moving follows splats x frames per second, not pixels: 5.3 W at 0.4-0.5M splats and
  // 30 fps, 3.5 W at 0.2M, 3.2 W at 15 fps (1.05 W idle), and the same 5.4-5.8 W at four times the pixels. Hence the
  // low LoD targets. They only matter where LoD is on: the page turns it off for small scenes on touch devices
  // (index.html, LOD_FREE_SPLATS), where all splats are drawn for less power than these targets cost.
  touch: {
    perf:    { fps: 30, min: 0.5, start: 1, move: 1, still: 2, side: 1080, lod: 0.25, shrink: true, sortMs: 200, lodMs: 1000 },
    default: { fps: 0, min: 0.75, start: 1, move: 1.5, still: 2, side: 1080, lod: 0.4, shrink: true, sortMs: 150, lodMs: 700 },
    high:    { fps: 0, min: 1, start: 1.5, move: 2, still: 3, side: 1440, lod: null, shrink: false, sortMs: 100, lodMs: 500 },
  },
  desktop: {
    perf:    { fps: 30, min: 0.5, start: 1, move: 1, still: 1, side: 1440, lod: 1.0, shrink: true, sortMs: 100, lodMs: 300 },
    default: { fps: 0, min: 0.75, start: 2, move: 2, still: 2, side: 2160, lod: null, shrink: false, sortMs: 0, lodMs: 0 },
    high:    { fps: 0, min: 1, start: 2, move: 2, still: 2, side: 4320, lod: null, shrink: false, sortMs: 0, lodMs: 0 },
  },
};
export const QUALITIES = ["perf", "default", "high"];

export function pickQuality(params) {
  const q = params.get("q");
  if (QUALITIES.includes(q)) return q;
  try { const s = localStorage.getItem("quality"); if (QUALITIES.includes(s)) return s; } catch { /* storage may be blocked */ }
  return "default";
}
export function saveQuality(q) { try { localStorage.setItem("quality", q); } catch { /* storage may be blocked */ } }

export class Frames {
  constructor({ renderer, spark, camera, params, touch }) {
    Object.assign(this, { renderer, spark, camera, params, touch });
    this.always = params.get("always") === "1";
    this.lodDefault = spark.lodSplatCount;        // undefined: Spark picks its device default
    this.pos = new THREE.Vector3(); this.quat = new THREE.Quaternion(); this.proj = new THREE.Matrix4();
    this.invalid = true; this.lastMove = -1e9; this.lastRender = -1e9; this.lastLod = -1e9; this.ratio = 0; this.moving = false;
    this.lastTick = 0; this.nominal = Infinity; this.dts = [];
    this.readbacks = [];
    if (params.get("rb") !== "0") this._deferReadback();
    this.setQuality(pickQuality(params));
  }

  setQuality(q) {
    const p = PRESETS[this.touch ? "touch" : "desktop"][q], num = (k) => { const v = parseFloat(this.params.get(k)); return v >= 0 ? v : null; };
    this.quality = q;
    this.fps = num("fps") ?? p.fps; this.fpsFixed = num("fps") !== null;   // ?fps= pins the cap
    const pr = num("pr");
    this.caps = { min: p.min, move: pr || p.move, still: pr || p.still, side: pr ? Infinity : p.side, shrink: p.shrink };
    this.adaptive = !pr && this.params.get("adapt") !== "0";
    this.moveRatio = pr || p.start; this.failed = new Map(); this._bucket();
    const lodn = num("lodn");
    this.spark.lodSplatCount = lodn ? lodn * 1e6 : p.lod ? p.lod * 1e6 : this.lodDefault;
    this.spark.minSortIntervalMs = num("sortms") ?? p.sortMs;
    this.lodMs = num("lodms") ?? p.lodMs;
    this.invalidate();
  }

  // The page calls this when the picture changed in a way neither the camera nor Spark shows.
  invalidate() { this.invalid = true; }

  _ratioFor(cap) {
    const side = Math.max(1, Math.min(innerWidth, innerHeight));
    return Math.min(window.devicePixelRatio, cap, this.caps.side / side);
  }

  // Call at the start of every animation tick, before anything is drawn. With a frame-rate cap there are ticks
  // between two frames; the readback waits for the tick of the next frame, when the GPU has had the longest time to
  // finish the last one.
  begin(now) { if (!(this.fps > 0) || now - this.lastRender >= 1000 / this.fps - 3) this._pollReadbacks(); }

  // Call once per tick after the controls moved the camera. Returns true when a frame should be rendered now.
  due(now) {
    const cam = this.camera, spark = this.spark;
    const moved = !cam.position.equals(this.pos) || !cam.quaternion.equals(this.quat) || !cam.projectionMatrix.equals(this.proj);
    if (moved) this.lastMove = now;
    const wasMoving = this.moving;
    this.moving = now - this.lastMove < STILL_MS;
    this._tick(now);
    const ratio = this._ratioFor(this.moving ? this.moveRatio : this.caps.still);
    // A sort that is wanted but neither running nor scheduled only starts from Spark's update, which runs when a frame
    // is rendered.
    const sortWaits = spark.sortDirty && !spark.sorting && spark.sortTimeoutId === undefined;
    const want = this.always || moved || this.invalid || ratio !== this.ratio || spark.dirty || sortWaits;
    if (!want) return false;
    // The cap applies to motion only: the frame after a stop and Spark's refinements should appear without delay.
    if (this.fps > 0 && this.moving && now - this.lastRender < 1000 / this.fps - 3) return false;
    if (ratio !== this.ratio) {
      this.ratio = ratio;
      this.renderer.setPixelRatio(ratio);
      // Spark's LoD picks splats by their size in pixels. Tie that to the still resolution, so that changing the
      // resolution with the motion does not change the splat set (each change costs a full sort). Spark reads the
      // canvas size after its LoD step, so it has to learn the new size here, together with the new scale.
      spark.lodRenderScale = ratio / this._ratioFor(this.caps.still);
      this.renderer.getDrawingBufferSize(spark.renderSize);
    }
    if (wasMoving && this.moving) this._adapt(now, now - this.lastRender);
    // Spark starts a LoD pass from every rendered frame whose view moved, and on a phone one pass keeps a worker
    // thread busy for 0.2-0.4 s: while moving that is a CPU core at 90 %. Let it start one only every lodMs.
    spark.enableDriveLod = !this.moving || now - this.lastLod >= this.lodMs;
    if (spark.enableDriveLod) this.lastLod = now;
    this.pos.copy(cam.position); this.quat.copy(cam.quaternion); this.proj.copy(cam.projectionMatrix);
    this.invalid = false; this.lastRender = now;
    return true;
  }

  _bucket() { this.bucket = { ms: 0, lost: 0 }; this.bad = 0; this.good = 0; this.heavy = 0; this.hitches = []; }

  // The display's own tick interval: the smallest median of 15 consecutive ticks. (Phones switch between 60 and
  // 120 Hz, so this is only the reference when there is no frame-rate cap.)
  _tick(now) {
    const dt = now - this.lastTick;
    this.lastTick = now;
    if (!(dt > 0 && dt < 1000)) return;
    this.dts.push(dt);
    if (this.dts.length === 15) { const m = this.dts.sort((a, b) => a - b)[7]; this.dts = []; if (m < this.nominal) this.nominal = m; }
  }

  // Adapts the moving resolution to the device. The signal is lost time: while moving, a frame should follow the last
  // one after `interval`; whatever a gap exceeds that by (beyond half an interval of jitter) was lost to a saturated GPU
  // or to the main thread waiting for it. Measured on a Pixel 10: just below saturation the viewer runs evenly; at
  // saturation every depth readback blocks for 60-130 ms.
  // Each second of motion is judged: two in a row that lost more than 8 % step the ratio down, six in a row that lost
  // less than 3 % step it up again. A single late frame (a sort, a LoD update) does not count.
  // At the lowest ratio the frame rate gives way next (display rate, 60, 30), but only when two seconds in a row
  // lost more than HEAVY_LOSS: then the device shows fewer than three of four frames, most of them late, and an even
  // lower rate looks steadier. A device that merely dips below the display's rate on a hard stretch (a Pixel 10
  // without LoD: 47-60 fps) keeps the higher rate, as the owner wants for every preset but the battery saver.
  // The splat count gives way last.
  // Stutter lowers the cap at once, whatever the resolution: blur while moving is acceptable, uneven motion is not
  // (the owner's rule). A stutter is a gap of HITCH intervals; two seconds with one among the last five lower the cap
  // a step (display rate, 60, 30). Measured on a Pixel 10 at the display rate: 56 fps, but p99 77 ms and gaps to
  // 110 ms from Spark's sort and depth readback, which a lower resolution does not remove; capped at 30 fps the same
  // scene ran with p99 26-36 ms. A lower cap also leaves room for a higher resolution again.
  _adapt(now, gap) {
    if (!this.adaptive || this.nominal === Infinity) return;
    const interval = this.fps > 0 ? Math.max(1000 / this.fps, this.nominal) : this.nominal, b = this.bucket;
    b.ms += gap; if (gap > 1.5 * interval) b.lost += gap - interval;
    if (gap > HITCH * interval) b.hitch = true;
    if (b.ms < 1000) return;
    const lost = b.lost / b.ms;
    this.bucket = { ms: 0, lost: 0 };
    this.hitches.push(!!b.hitch); if (this.hitches.length > HITCH_WINDOW) this.hitches.shift();
    const rate = 1000 / interval, cap = rate > 66 ? 60 : rate > 33 ? 30 : 0;
    if (cap && !this.fpsFixed && this.hitches.filter(Boolean).length >= HITCH_SECONDS) {
      this.fps = cap; this.failed.clear(); this.hitches = []; this.bad = 0; this.good = 0; this.heavy = 0;
      return;
    }
    if (lost > 0.08) { this.bad++; this.good = 0; } else { this.bad = 0; this.good = lost < 0.03 ? this.good + 1 : 0; }
    this.heavy = lost > HEAVY_LOSS ? this.heavy + 1 : 0;
    const i = STEPS.findLastIndex((v) => v <= this.moveRatio);
    if (this.bad >= 2) {
      this.bad = 0;
      this.failed.set(this.moveRatio, now);
      if (i > 0 && STEPS[i - 1] >= this.caps.min) this.moveRatio = STEPS[i - 1];
      // The lower cap stays for the session: trying the higher rate again would bring the stutter back each time.
      // The ratios that failed at the higher rate get a fresh chance.
      else if (cap && !this.fpsFixed) { if (this.heavy >= 2) { this.fps = cap; this.failed.clear(); this.heavy = 0; } }
      // At the lowest resolution and 30 fps the per-splat work is what is left: draw fewer splats. This is not undone
      // either, because every change of the target costs a LoD pass and a sort.
      else if (this.caps.shrink) this.spark.lodSplatCount = Math.max(2e5, 0.75 * (this.spark.lodSplatCount ?? this.spark.defaultSplatTarget()));
    } else if (this.good >= 6) {
      this.good = 0;
      const up = STEPS[i + 1];
      if (up && up <= this.caps.move && !(now - (this.failed.get(up) ?? -Infinity) < RETRY_MS)) this.moveRatio = up;
    }
  }

  // Replaces three's readRenderTargetPixelsAsync, which Spark uses to read splat depths for sorting. Same GL calls,
  // but the blocking getBufferSubData runs in begin() instead of in a timer between two ticks.
  _deferReadback() {
    const renderer = this.renderer, gl = renderer.getContext(), original = renderer.readRenderTargetPixelsAsync.bind(renderer);
    renderer.readRenderTargetPixelsAsync = (target, x, y, width, height, buffer, face, textureIndex = 0) => {
      const tex = target.textures[textureIndex], fb = renderer.properties.get(target).__webglFramebuffer;
      if (!fb || face !== undefined || tex.format !== THREE.RGBAFormat || tex.type !== THREE.UnsignedByteType) return original(target, x, y, width, height, buffer, face, textureIndex);
      const current = renderer.getRenderTarget(), pbo = gl.createBuffer();
      renderer.state.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, buffer.byteLength, gl.STREAM_READ);
      if (target.textures.length > 1) gl.readBuffer(gl.COLOR_ATTACHMENT0 + textureIndex);
      gl.readPixels(x, y, width, height, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      renderer.state.bindFramebuffer(gl.FRAMEBUFFER, current ? renderer.properties.get(current).__webglFramebuffer : null);
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      return new Promise((resolve) => {
        this.readbacks.push({ pbo, sync, buffer, resolve });
        // Ticks stop while the page is hidden; a timer still fires there, so a sort never waits forever.
        if (!this.readbackTimer) this.readbackTimer = setInterval(() => { if (performance.now() - this.lastPoll > 500) this._pollReadbacks(); }, 500);
      });
    };
  }

  _pollReadbacks() {
    this.lastPoll = performance.now();
    if (!this.readbacks.length) return;
    const gl = this.renderer.getContext();
    this.readbacks = this.readbacks.filter((r) => {
      const s = gl.clientWaitSync(r.sync, 0, 0);
      if (s === gl.TIMEOUT_EXPIRED) return true;
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, r.pbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, r.buffer);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      gl.deleteBuffer(r.pbo); gl.deleteSync(r.sync);
      r.resolve(r.buffer);
      return false;
    });
    if (!this.readbacks.length) { clearInterval(this.readbackTimer); this.readbackTimer = 0; }
  }
}

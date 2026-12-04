// Touch controls for phones and tablets.
// - Left half: a floating move stick. Its centre is wherever the finger goes down; the knob follows the finger
//   (analogue: a small push walks slowly). Forward/back stay horizontal (no climbing when looking up).
// - Bottom right: up and down buttons (world vertical), so changing height needs no turning.
// - Right half (outside the buttons): drag the view (the scene follows the finger: swipe left turns right, swipe up
//   looks down; x = yaw about world up, y = pitch, clamped). Two fingers that go down together (within PINCH_MS) on
//   the same half: pinch to zoom (the field of view, as the mouse wheel on a desktop; the page applies it through
//   onZoom), and two quick two-finger taps restore the default (onZoomReset, as the middle button). Pinching used to
//   move forward and back, which the left stick already does, and phones had no zoom at all. One finger on each half
//   keeps its half's role (move and look), however close together they land: thumbs on both halves at once used to
//   start a pinch.
// Pointer events, so the pad, the up/down buttons and a look drag all work at the same time. The page itself must
// not zoom: index.html sets the viewport (user-scalable=no) and touch-action:none, and blocks Safari's gestures.
import * as THREE from "three";

const CSS = `
.tud { position:fixed; z-index:10; touch-action:none; user-select:none; -webkit-user-select:none; }
.tud b { position:absolute; width:52px; height:52px; border-radius:14px; background:rgba(22,20,18,.42);
  border:1px solid rgba(255,255,255,.28); color:rgba(244,241,234,.85); font:22px/52px system-ui,sans-serif; text-align:center;
  pointer-events:none; transition:background .08s; }
.tud b.on { background:rgba(244,241,234,.5); color:#161412; }
.fstick { position:fixed; width:120px; height:120px; margin:-60px 0 0 -60px; border-radius:50%; display:none;
  background:rgba(22,20,18,.3); border:1px solid rgba(255,255,255,.25); pointer-events:none; z-index:10; }
.fstick i { position:absolute; left:50%; top:50%; width:52px; height:52px; margin:-26px 0 0 -26px; border-radius:50%;
  background:rgba(244,241,234,.55); border:1px solid rgba(255,255,255,.5); }
.tud { right:calc(18px + env(safe-area-inset-right)); bottom:calc(18px + env(safe-area-inset-bottom)); width:60px; height:124px; }
.tud .u { left:4px; top:0; } .tud .d { left:4px; bottom:0; }
.tcap { position:absolute; left:0; right:0; top:-20px; text-align:center; font:12px system-ui,sans-serif;
  color:rgba(244,241,234,.75); pointer-events:none; white-space:nowrap; }
.tud .tcap { left:-30px; right:-30px; }
.lookhint { position:fixed; bottom:calc(30px + env(safe-area-inset-bottom)); max-width:45vw;
  font:13px system-ui,sans-serif; color:rgba(244,241,234,.8); background:rgba(22,20,18,.45); padding:6px 12px;
  border-radius:14px; pointer-events:none; z-index:10; transition:opacity .8s; white-space:nowrap; }
.lookhint.l { left:calc(16px + env(safe-area-inset-left)); } .lookhint.r { right:calc(96px + env(safe-area-inset-right)); }
.lookhint.gone { opacity:0; }
`;
const PINCH_MS = 250;   // two touches starting this close together are a pinch
const R = 50;           // stick knob travel radius, px
const LOOK_DEG_PER_PX = 0.22;
const TAP_MS = 300;      // a two-finger touch shorter than this that hardly moved is a tap
const TAP_PX = 15;
const DOUBLE_TAP_MS = 500;

// Dead zone + quadratic response: small deflections give fine control.
function shape(v) {
  const a = Math.abs(v);
  if (a < 0.1) return 0;
  const t = (a - 0.1) / 0.9;
  return Math.sign(v) * t * t;
}

export function shouldShowJoysticks() {
  const q = new URLSearchParams(location.search).get("joy");
  if (q === "1") return true;
  if (q === "0") return false;
  return matchMedia("(pointer: coarse)").matches || "ontouchstart" in window;
}

export class Joysticks {
  constructor({ canvas, getSpeed, labels = ["移動", "轉向"], onZoom, onZoomReset } = {}) {
    const style = document.createElement("style");
    style.textContent = CSS;
    document.head.appendChild(style);
    this.stickEl = document.createElement("div");
    this.stickEl.className = "fstick";
    this.stickEl.innerHTML = "<i></i>";
    this.knob = this.stickEl.querySelector("i");
    this.ud = document.createElement("div");
    this.ud.className = "tud";
    this.ud.innerHTML = '<span class="tcap">⇅</span><b class="u">⤒</b><b class="d">⤓</b>';
    this.hints = [document.createElement("div"), document.createElement("div")];
    this.hints[0].className = "lookhint l"; this.hints[1].className = "lookhint r";
    document.body.append(this.stickEl, this.ud, ...this.hints);
    this.setLabels(...labels);
    this.getSpeed = getSpeed ?? (() => 1.5);
    this.move = { x: 0, y: 0, z: 0 };   // right, forward, up in [-1, 1]
    this.udPtrs = new Map();
    this.look = new Map();               // pointerId -> { x, y, x0, y0, t, role: "stick" | "look" | "pinch" }
    this.yaw = 0; this.pitch = 0;
    this.pinchDist = null; this.pinchT = 0; this.pinchMoved = 0; this.lastTap = -1e9;
    this.zoom = 1;                       // set by the page: >1 when zoomed in, so a drag turns proportionally slower
    this.onZoom = onZoom; this.onZoomReset = onZoomReset;
    this._e = new THREE.Euler(0, 0, 0, "YXZ");
    this._f = new THREE.Vector3();
    this._r = new THREE.Vector3();
    this._up = new THREE.Vector3(0, 1, 0);
    this._bindUd(); this._bindCanvas(canvas);
  }

  setLabels(move, look) {
    this.hints[0].textContent = `◀ ${move}`;
    this.hints[1].textContent = `${look} ▶`;
  }

  get active() { return this.udPtrs.size > 0 || this.look.size > 0; }

  _gone() { for (const h of this.hints) h.classList.add("gone"); }

  _bindUd() {
    const el = this.ud, bu = el.querySelector(".u"), bd = el.querySelector(".d");
    const upd = () => {
      const v = [...this.udPtrs.values()];
      const up = v.includes(1), dn = v.includes(-1);
      this.move.z = (up ? 1 : 0) - (dn ? 1 : 0);
      bu.classList.toggle("on", up); bd.classList.toggle("on", dn);
    };
    const which = (e) => { const r = el.getBoundingClientRect(); return e.clientY < r.top + r.height / 2 ? 1 : -1; };
    el.addEventListener("pointerdown", (e) => {
      e.preventDefault(); e.stopPropagation(); this._gone();
      try { el.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      this.udPtrs.set(e.pointerId, which(e)); upd();
    });
    el.addEventListener("pointermove", (e) => { if (this.udPtrs.has(e.pointerId)) { e.preventDefault(); this.udPtrs.set(e.pointerId, which(e)); upd(); } });
    const end = (e) => { if (this.udPtrs.delete(e.pointerId)) upd(); };
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) el.addEventListener(t, end);
  }

  _bindCanvas(el) {
    el.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      e.preventDefault(); this._gone();
      try { el.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      const now = performance.now();
      const p = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, t: now, role: e.clientX < innerWidth / 2 ? "stick" : "look" };
      const other = [...this.look.values()].find((q) => q.role !== "pinch" && now - q.t < PINCH_MS);
      const sameHalf = other && (other.x0 < innerWidth / 2) === (p.x0 < innerWidth / 2);
      if (other && sameHalf && this.look.size === 1) {   // a second finger right after the first, on its half: both pinch
        if (other.role === "stick") this._stickOff();
        other.role = p.role = "pinch"; this.pinchDist = null; this.pinchT = now; this.pinchMoved = 0;
      } else if (p.role === "stick" && [...this.look.values()].some((q) => q.role === "stick")) p.role = "look"; // one stick
      this.look.set(e.pointerId, p);
      if (p.role === "stick") {
        this.stickEl.style.left = `${p.x0}px`; this.stickEl.style.top = `${p.y0}px`;
        this.knob.style.transform = ""; this.stickEl.style.display = "block";
      }
    });
    el.addEventListener("pointermove", (e) => {
      const p = this.look.get(e.pointerId);
      if (!p) return;
      e.preventDefault();
      const dx = e.clientX - p.x, dy = e.clientY - p.y;
      p.x = e.clientX; p.y = e.clientY;
      // drag the view: the scene follows the finger (swipe left turns right, swipe up looks down)
      if (p.role === "look") { this.yaw += (dx * LOOK_DEG_PER_PX) / this.zoom; this.pitch += (dy * LOOK_DEG_PER_PX) / this.zoom; return; }
      if (p.role === "stick") {
        let sx = p.x - p.x0, sy = p.y - p.y0;
        const d = Math.hypot(sx, sy);
        if (d > R) { sx *= R / d; sy *= R / d; }
        this.knob.style.transform = `translate(${sx}px, ${sy}px)`;
        this.move.x = sx / R; this.move.y = -sy / R;
        return;
      }
      const q = [...this.look.values()].filter((v) => v.role === "pinch");
      if (q.length === 2) {
        const dist = Math.hypot(q[0].x - q[1].x, q[0].y - q[1].y);
        // Spreading the fingers zooms in: the field of view shrinks in proportion, so the scene under the fingers
        // grows with them.
        if (this.pinchDist !== null && dist > 0) this.onZoom?.(this.pinchDist / dist);
        this.pinchDist = dist;
        this.pinchMoved = Math.max(this.pinchMoved, ...q.map((v) => Math.hypot(v.x - v.x0, v.y - v.y0)));
      }
    });
    const end = (e) => {
      const p = this.look.get(e.pointerId);
      if (!p) return;
      this.look.delete(e.pointerId);
      if (p.role === "stick") this._stickOff();
      if (p.role === "pinch") {
        const now = performance.now();
        if (now - this.pinchT < TAP_MS && this.pinchMoved < TAP_PX) {   // a two-finger tap; two in a row reset the zoom
          if (now - this.lastTap < DOUBLE_TAP_MS) { this.onZoomReset?.(); this.lastTap = -1e9; } else this.lastTap = now;
        }
        this.pinchDist = null; this.pinchT = -1e9;
        for (const q of this.look.values()) if (q.role === "pinch") q.role = "look";
      }
    };
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) el.addEventListener(t, end);
  }

  _stickOff() {
    this.move.x = this.move.y = 0;
    this.stickEl.style.display = "none";
  }

  // Call once per frame; dt in seconds. World up is +Y (the splat mesh is levelled).
  update(camera, dt) {
    dt = Math.min(dt, 0.1);
    if (this.yaw || this.pitch) {
      const e = this._e.setFromQuaternion(camera.quaternion, "YXZ");
      e.y += THREE.MathUtils.degToRad(this.yaw);
      e.x = THREE.MathUtils.clamp(e.x + THREE.MathUtils.degToRad(this.pitch), -1.48, 1.48);
      e.z = 0;
      camera.quaternion.setFromEuler(e);
      this.yaw = this.pitch = 0;
    }
    camera.getWorldDirection(this._f);
    const x = shape(this.move.x), y = shape(this.move.y), z = this.move.z;
    if (x || y || z) {
      const v = this.getSpeed() * dt, h = this._r.copy(this._f).setY(0);
      if (h.lengthSq() < 1e-8) h.set(0, 0, -1).applyQuaternion(camera.quaternion).setY(0);
      h.normalize();                                            // horizontal forward
      const right = new THREE.Vector3().crossVectors(h, this._up);
      camera.position.addScaledVector(h, y * v).addScaledVector(right, x * v).addScaledVector(this._up, z * v);
    }
  }
}

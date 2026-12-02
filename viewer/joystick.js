// Touch controls for phones and tablets (replaces fixed on-screen sticks and SparkControls on touch devices).
// - Left half: a floating move stick. Its centre is wherever the finger goes down; the knob follows the finger.
//   Moves along the view direction (looking up and pushing forward climbs) and strafes sideways.
// - Right half: drag to look (no stick drawn): x = yaw about world up, y = pitch (clamped).
// - Two fingers that go down together (within PINCH_MS) anywhere: pinch to move forward/back, as before.
// Pointer events, so the stick and the look drag work at the same time. The page itself must not zoom:
// index.html sets the viewport (user-scalable=no) and touch-action:none, and blocks Safari's gesture events.
import * as THREE from "three";

const CSS = `
.joyhint { position:fixed; bottom:calc(28px + env(safe-area-inset-bottom)); font:13px system-ui,sans-serif;
           color:rgba(244,241,234,.8); background:rgba(22,20,18,.45); padding:6px 12px; border-radius:14px;
           pointer-events:none; z-index:10; transition:opacity .8s; }
.joyhint.l { left:calc(16px + env(safe-area-inset-left)); }
.joyhint.r { right:calc(16px + env(safe-area-inset-right)); }
.joyhint.gone { opacity:0; }
.fstick { position:fixed; width:120px; height:120px; margin:-60px 0 0 -60px; border-radius:50%; display:none;
          background:rgba(22,20,18,.3); border:1px solid rgba(255,255,255,.25); pointer-events:none; z-index:10; }
.fstick i { position:absolute; left:50%; top:50%; width:52px; height:52px; margin:-26px 0 0 -26px; border-radius:50%;
            background:rgba(244,241,234,.55); border:1px solid rgba(255,255,255,.5); }
`;
const R = 50;          // knob travel radius, px
const PINCH_MS = 250;  // two touches starting this close together are a pinch
const LOOK_DEG_PER_PX = 0.22;
const PINCH_M_PER_PX = 0.012;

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
  constructor({ canvas, getSpeed, labels = ["移動", "轉向"] } = {}) {
    const style = document.createElement("style");
    style.textContent = CSS;
    document.head.appendChild(style);
    this.stickEl = document.createElement("div");
    this.stickEl.className = "fstick";
    this.stickEl.innerHTML = "<i></i>";
    this.knob = this.stickEl.querySelector("i");
    this.hints = [document.createElement("div"), document.createElement("div")];
    this.hints[0].className = "joyhint l"; this.hints[1].className = "joyhint r";
    document.body.append(this.stickEl, ...this.hints);
    this.setLabels(...labels);
    this.getSpeed = getSpeed ?? (() => 1.5);
    this.ptrs = new Map();   // pointerId -> { role: "stick" | "look" | "pinch", x, y, x0, y0, t }
    this.stick = { x: 0, y: 0 };
    this.yaw = 0; this.pitch = 0; this.forward = 0; // accumulated since the last update
    this.pinchDist = null;
    this._e = new THREE.Euler(0, 0, 0, "YXZ");
    this._f = new THREE.Vector3();
    this._r = new THREE.Vector3();
    this._up = new THREE.Vector3(0, 1, 0);
    const el = canvas;
    el.addEventListener("pointerdown", (e) => this._down(e, el));
    el.addEventListener("pointermove", (e) => this._move(e));
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) el.addEventListener(t, (e) => this._up_(e));
  }

  setLabels(move, look) {
    this.hints[0].textContent = `◀ ${move}`;
    this.hints[1].textContent = `${look} ▶`;
  }

  get active() { return this.ptrs.size > 0; }

  _down(e, el) {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    e.preventDefault();
    try { el.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    for (const h of this.hints) h.classList.add("gone");
    const now = performance.now();
    const p = { role: e.clientX < innerWidth / 2 ? "stick" : "look", x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, t: now };
    // a second finger right after the first one: both become a pinch (the stick, if any, is dropped)
    const other = [...this.ptrs.values()].find((q) => q.role !== "pinch" && now - q.t < PINCH_MS);
    if (other && this.ptrs.size === 1) {
      if (other.role === "stick") this._stickOff();
      other.role = p.role = "pinch"; this.pinchDist = null;
    } else if (p.role === "stick" && [...this.ptrs.values()].some((q) => q.role === "stick")) {
      p.role = "look";  // only one stick
    }
    this.ptrs.set(e.pointerId, p);
    if (p.role === "stick") {
      this.stickEl.style.left = `${p.x0}px`; this.stickEl.style.top = `${p.y0}px`;
      this.knob.style.transform = ""; this.stickEl.style.display = "block";
    }
  }

  _move(e) {
    const p = this.ptrs.get(e.pointerId);
    if (!p) return;
    e.preventDefault();
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    if (p.role === "look") {
      this.yaw -= dx * LOOK_DEG_PER_PX; this.pitch -= dy * LOOK_DEG_PER_PX;
    } else if (p.role === "stick") {
      let sx = p.x - p.x0, sy = p.y - p.y0;
      const d = Math.hypot(sx, sy);
      if (d > R) { sx *= R / d; sy *= R / d; }
      this.knob.style.transform = `translate(${sx}px, ${sy}px)`;
      this.stick.x = sx / R; this.stick.y = -sy / R; // up on screen = forward
    } else if (p.role === "pinch") {
      const q = [...this.ptrs.values()].filter((v) => v.role === "pinch");
      if (q.length === 2) {
        const dist = Math.hypot(q[0].x - q[1].x, q[0].y - q[1].y);
        if (this.pinchDist !== null) this.forward += (dist - this.pinchDist) * PINCH_M_PER_PX;
        this.pinchDist = dist;
      }
    }
  }

  _up_(e) {
    const p = this.ptrs.get(e.pointerId);
    if (!p) return;
    this.ptrs.delete(e.pointerId);
    if (p.role === "stick") this._stickOff();
    if (p.role === "pinch") {  // the remaining pinch finger turns into a look drag
      this.pinchDist = null;
      for (const q of this.ptrs.values()) if (q.role === "pinch") q.role = "look";
    }
  }

  _stickOff() {
    this.stick.x = this.stick.y = 0;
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
    const mx = shape(this.stick.x), my = shape(this.stick.y);
    camera.getWorldDirection(this._f);                       // includes pitch: forward climbs when looking up
    if (mx || my) {
      this._r.crossVectors(this._f, this._up).normalize();     // horizontal right
      const v = this.getSpeed() * dt;
      camera.position.addScaledVector(this._f, my * v).addScaledVector(this._r, mx * v);
    }
    if (this.forward) {
      camera.position.addScaledVector(this._f, this.forward * this.getSpeed() / 1.5);
      this.forward = 0;
    }
  }
}

// Touch controls for phones and tablets.
// - Bottom left: a direction pad (forward / back / left / right, diagonals too). The finger may slide across it:
//   the direction follows the finger while it stays down. Forward/back stay horizontal (no climbing when looking up).
// - Bottom right: up and down buttons (world vertical), so changing height needs no turning.
// - Anywhere else: drag to look (x = yaw about world up, y = pitch, clamped). Two fingers that go down together
//   (within PINCH_MS) on the empty area: pinch to move forward/back along the view.
// Pointer events, so the pad, the up/down buttons and a look drag all work at the same time. The page itself must
// not zoom: index.html sets the viewport (user-scalable=no) and touch-action:none, and blocks Safari's gestures.
import * as THREE from "three";

const CSS = `
.tpad, .tud { position:fixed; z-index:10; touch-action:none; user-select:none; -webkit-user-select:none; }
.tpad { left:calc(18px + env(safe-area-inset-left)); bottom:calc(18px + env(safe-area-inset-bottom)); width:156px; height:156px; }
.tpad b, .tud b { position:absolute; width:52px; height:52px; border-radius:14px; background:rgba(22,20,18,.42);
  border:1px solid rgba(255,255,255,.28); color:rgba(244,241,234,.85); font:22px/52px system-ui,sans-serif; text-align:center;
  pointer-events:none; transition:background .08s; }
.tpad b.on, .tud b.on { background:rgba(244,241,234,.5); color:#161412; }
.tpad .f { left:52px; top:0; } .tpad .k { left:52px; bottom:0; } .tpad .l { left:0; top:52px; } .tpad .r { right:0; top:52px; }
.tud { right:calc(18px + env(safe-area-inset-right)); bottom:calc(18px + env(safe-area-inset-bottom)); width:60px; height:124px; }
.tud .u { left:4px; top:0; } .tud .d { left:4px; bottom:0; }
.tcap { position:absolute; left:0; right:0; top:-20px; text-align:center; font:12px system-ui,sans-serif;
  color:rgba(244,241,234,.75); pointer-events:none; white-space:nowrap; }
.tud .tcap { left:-30px; right:-30px; }
.lookhint { position:fixed; left:50%; bottom:calc(30px + env(safe-area-inset-bottom)); transform:translateX(-50%);
  font:13px system-ui,sans-serif; color:rgba(244,241,234,.8); background:rgba(22,20,18,.45); padding:6px 12px;
  border-radius:14px; pointer-events:none; z-index:10; transition:opacity .8s; white-space:nowrap; }
.lookhint.gone { opacity:0; }
`;
const PINCH_MS = 250;   // two touches on the empty area starting this close together are a pinch
const LOOK_DEG_PER_PX = 0.22;
const PINCH_M_PER_PX = 0.012;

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
    this.pad = document.createElement("div");
    this.pad.className = "tpad";
    this.pad.innerHTML = '<span class="tcap"></span><b class="f">▲</b><b class="l">◀</b><b class="r">▶</b><b class="k">▼</b>';
    this.ud = document.createElement("div");
    this.ud.className = "tud";
    this.ud.innerHTML = '<span class="tcap">⇅</span><b class="u">⤒</b><b class="d">⤓</b>';
    this.hint = document.createElement("div");
    this.hint.className = "lookhint";
    document.body.append(this.pad, this.ud, this.hint);
    this.setLabels(...labels);
    this.getSpeed = getSpeed ?? (() => 1.5);
    this.move = { x: 0, y: 0, z: 0 };   // right, forward, up in [-1, 1]
    this.padPtr = null; this.udPtrs = new Map();
    this.look = new Map();               // pointerId -> { x, y, t, pinch }
    this.yaw = 0; this.pitch = 0; this.forward = 0;
    this.pinchDist = null;
    this._e = new THREE.Euler(0, 0, 0, "YXZ");
    this._f = new THREE.Vector3();
    this._r = new THREE.Vector3();
    this._up = new THREE.Vector3(0, 1, 0);
    this._bindPad(); this._bindUd(); this._bindLook(canvas);
  }

  setLabels(move, look) {
    this.pad.querySelector(".tcap").textContent = move;
    this.hint.textContent = `☝ ${look}`;
  }

  get active() { return this.padPtr !== null || this.udPtrs.size > 0 || this.look.size > 0; }

  _gone() { this.hint.classList.add("gone"); }

  _bindPad() {
    const el = this.pad, b = Object.fromEntries([...el.querySelectorAll("b")].map((x) => [x.className, x]));
    const set = (e) => {
      const r = el.getBoundingClientRect();
      const dx = (e.clientX - (r.left + r.width / 2)) / (r.width / 2), dy = (e.clientY - (r.top + r.height / 2)) / (r.height / 2);
      // a direction from the finger's angle (8 sectors), nothing in the small centre
      let x = 0, y = 0;
      if (Math.hypot(dx, dy) > 0.22) {
        const a = Math.atan2(-dy, dx), s = Math.round(a / (Math.PI / 4));
        x = Math.round(Math.cos(s * Math.PI / 4)); y = Math.round(Math.sin(s * Math.PI / 4));
      }
      this.move.x = x; this.move.y = y;
      b.f.classList.toggle("on", y > 0); b.k.classList.toggle("on", y < 0);
      b.r.classList.toggle("on", x > 0); b.l.classList.toggle("on", x < 0);
    };
    const end = (e) => {
      if (e.pointerId !== this.padPtr) return;
      this.padPtr = null; this.move.x = this.move.y = 0;
      for (const x of Object.values(b)) x.classList.remove("on");
    };
    el.addEventListener("pointerdown", (e) => {
      e.preventDefault(); e.stopPropagation(); this._gone();
      if (this.padPtr !== null) return;
      this.padPtr = e.pointerId; try { el.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      set(e);
    });
    el.addEventListener("pointermove", (e) => { if (e.pointerId === this.padPtr) { e.preventDefault(); set(e); } });
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) el.addEventListener(t, end);
  }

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

  _bindLook(el) {
    el.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      e.preventDefault(); this._gone();
      try { el.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      const now = performance.now(), p = { x: e.clientX, y: e.clientY, t: now, pinch: false };
      const other = [...this.look.values()].find((q) => !q.pinch && now - q.t < PINCH_MS);
      if (other && this.look.size === 1) { other.pinch = p.pinch = true; this.pinchDist = null; }
      this.look.set(e.pointerId, p);
    });
    el.addEventListener("pointermove", (e) => {
      const p = this.look.get(e.pointerId);
      if (!p) return;
      e.preventDefault();
      const dx = e.clientX - p.x, dy = e.clientY - p.y;
      p.x = e.clientX; p.y = e.clientY;
      if (!p.pinch) { this.yaw -= dx * LOOK_DEG_PER_PX; this.pitch -= dy * LOOK_DEG_PER_PX; return; }
      const q = [...this.look.values()].filter((v) => v.pinch);
      if (q.length === 2) {
        const dist = Math.hypot(q[0].x - q[1].x, q[0].y - q[1].y);
        if (this.pinchDist !== null) this.forward += (dist - this.pinchDist) * PINCH_M_PER_PX;
        this.pinchDist = dist;
      }
    });
    const end = (e) => {
      const p = this.look.get(e.pointerId);
      if (!p) return;
      this.look.delete(e.pointerId);
      if (p.pinch) { this.pinchDist = null; for (const q of this.look.values()) q.pinch = false; } // the other finger looks on
    };
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) el.addEventListener(t, end);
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
    const { x, y, z } = this.move;
    if (x || y || z) {
      const v = this.getSpeed() * dt, h = this._r.copy(this._f).setY(0);
      if (h.lengthSq() < 1e-8) h.set(0, 0, -1).applyQuaternion(camera.quaternion).setY(0);
      h.normalize();                                            // horizontal forward
      const right = new THREE.Vector3().crossVectors(h, this._up);
      const n = x && y ? Math.SQRT1_2 : 1;                      // diagonals at the same speed
      camera.position.addScaledVector(h, y * n * v).addScaledVector(right, x * n * v).addScaledVector(this._up, z * v);
    }
    if (this.forward) {
      camera.position.addScaledVector(this._f, this.forward * this.getSpeed() / 1.5);
      this.forward = 0;
    }
  }
}

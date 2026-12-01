// Two on-screen joysticks for touch devices (left: move, right: turn).
// Left stick moves along the view direction (so looking up and pushing forward climbs) and strafes sideways.
// Right stick turns: x = yaw about world up, y = pitch (clamped). Pointer events, so both sticks work at once.
import * as THREE from "three";

const CSS = `
.joy { position:fixed; bottom:calc(24px + env(safe-area-inset-bottom)); width:132px; height:132px; border-radius:50%;
       background:rgba(22,20,18,.35); border:1px solid rgba(255,255,255,.22); touch-action:none; user-select:none;
       -webkit-user-select:none; z-index:10; }
.joy.left { left:calc(20px + env(safe-area-inset-left)); }
.joy.right { right:calc(20px + env(safe-area-inset-right)); }
.joy i { position:absolute; left:50%; top:50%; width:56px; height:56px; margin:-28px 0 0 -28px; border-radius:50%;
         background:rgba(244,241,234,.55); border:1px solid rgba(255,255,255,.5); pointer-events:none; }
.joy b { position:absolute; left:0; right:0; top:-20px; text-align:center; font:12px system-ui,sans-serif;
         color:rgba(244,241,234,.75); pointer-events:none; }
`;

function makeStick(side, label) {
  const el = document.createElement("div");
  el.className = `joy ${side}`;
  el.innerHTML = `<b>${label}</b><i></i>`;
  const knob = el.querySelector("i");
  const st = { x: 0, y: 0, id: null, el };
  const R = 52; // knob travel radius in px
  const set = (e) => {
    const r = el.getBoundingClientRect();
    let dx = e.clientX - (r.left + r.width / 2), dy = e.clientY - (r.top + r.height / 2);
    const d = Math.hypot(dx, dy);
    if (d > R) { dx *= R / d; dy *= R / d; }
    knob.style.transform = `translate(${dx}px, ${dy}px)`;
    st.x = dx / R; st.y = -dy / R; // up on screen = +y
  };
  const end = (e) => {
    if (e.pointerId !== st.id) return;
    st.id = null; st.x = st.y = 0; knob.style.transform = "";
  };
  el.addEventListener("pointerdown", (e) => {
    e.preventDefault(); e.stopPropagation();
    st.id = e.pointerId; el.setPointerCapture(e.pointerId); set(e);
  });
  el.addEventListener("pointermove", (e) => { if (e.pointerId === st.id) { e.preventDefault(); e.stopPropagation(); set(e); } });
  el.addEventListener("pointerup", end);
  el.addEventListener("pointercancel", end);
  el.addEventListener("lostpointercapture", end);
  return st;
}

// Dead zone + quadratic response: small deflections give fine control.
function shape(v) {
  const a = Math.abs(v);
  if (a < 0.12) return 0;
  const t = (a - 0.12) / 0.88;
  return Math.sign(v) * t * t;
}

export function shouldShowJoysticks() {
  const q = new URLSearchParams(location.search).get("joy");
  if (q === "1") return true;
  if (q === "0") return false;
  return matchMedia("(pointer: coarse)").matches || "ontouchstart" in window;
}

export class Joysticks {
  constructor({ getSpeed, turnRate = 100, pitchRate = 70, labels = ["移動", "轉向"] } = {}) {
    const style = document.createElement("style");
    style.textContent = CSS;
    document.head.appendChild(style);
    this.move = makeStick("left", labels[0]);
    this.look = makeStick("right", labels[1]);
    document.body.append(this.move.el, this.look.el);
    this.getSpeed = getSpeed ?? (() => 1.5);
    this.turnRate = THREE.MathUtils.degToRad(turnRate);
    this.pitchRate = THREE.MathUtils.degToRad(pitchRate);
    this._e = new THREE.Euler(0, 0, 0, "YXZ");
    this._f = new THREE.Vector3();
    this._r = new THREE.Vector3();
    this._up = new THREE.Vector3(0, 1, 0);
  }

  setLabels(move, look) {
    this.move.el.querySelector("b").textContent = move;
    this.look.el.querySelector("b").textContent = look;
  }

  get active() { return this.move.id !== null || this.look.id !== null; }

  // Call once per frame after other controls; dt in seconds. World up is +Y (the splat mesh is levelled).
  update(camera, dt) {
    dt = Math.min(dt, 0.1);
    const lx = shape(this.look.x), ly = shape(this.look.y);
    if (lx || ly) {
      const e = this._e.setFromQuaternion(camera.quaternion, "YXZ");
      e.y -= lx * this.turnRate * dt;
      e.x = THREE.MathUtils.clamp(e.x + ly * this.pitchRate * dt, -1.48, 1.48);
      e.z = 0;
      camera.quaternion.setFromEuler(e);
    }
    const mx = shape(this.move.x), my = shape(this.move.y);
    if (mx || my) {
      camera.getWorldDirection(this._f);                       // includes pitch: forward climbs when looking up
      this._r.crossVectors(this._f, this._up).normalize();     // horizontal right
      const v = this.getSpeed() * dt;
      camera.position.addScaledVector(this._f, my * v).addScaledVector(this._r, mx * v);
    }
  }
}

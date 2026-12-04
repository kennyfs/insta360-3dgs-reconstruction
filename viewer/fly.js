// Desktop controls modelled on Minecraft creative flight.
//   W A S D   move horizontally relative to where you look (pitch does not change height)
//   Space / Shift   up / down        Ctrl (or double-tap W)   sprint
//   click the view  lock the mouse (Pointer Lock): moving the mouse looks around; Esc releases it
//   F   fullscreen. In fullscreen Chrome lets the page keep Ctrl+W (Keyboard Lock), so sprinting cannot close the tab.
// Without pointer lock (unsupported or refused) dragging with the left button looks around instead.
import * as THREE from "three";

const MOVE_CODES = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "Space", "ShiftLeft", "ShiftRight", "ControlLeft", "ControlRight",
  "KeyQ", "KeyE"]);

export class FlyControls {
  constructor({ canvas, getSpeed, sprint = 3, sensitivity = 0.0022, onLockChange } = {}) {
    this.canvas = canvas;
    this.getSpeed = getSpeed ?? (() => 1.5);
    this.sprint = sprint;
    this.sens = sensitivity;
    this.keys = new Set();
    this.dx = 0; this.dy = 0;            // accumulated mouse movement since the last update
    this.zoom = 1;                        // set by the page: >1 when zoomed in, so the mouse turns proportionally slower
    this.dragging = false;
    this.tapSprint = false; this._lastW = -1e9;
    this._e = new THREE.Euler(0, 0, 0, "YXZ");
    this._f = new THREE.Vector3(); this._r = new THREE.Vector3();

    const typing = (e) => ["INPUT", "SELECT", "TEXTAREA"].includes(e.target?.tagName);
    addEventListener("keydown", (e) => {
      if (typing(e)) return;
      if (e.code === "KeyF" && !e.repeat) { this.toggleFullscreen(); return; }
      if (!MOVE_CODES.has(e.code)) return;
      e.preventDefault();                 // Space would scroll or click a focused button, Ctrl+S/D open dialogs
      if (e.code === "KeyW" && !e.repeat) {
        const now = performance.now();
        if (now - this._lastW < 280) this.tapSprint = true;
        this._lastW = now;
      }
      this.keys.add(e.code);
      this._guard();
    });
    addEventListener("keyup", (e) => {
      this.keys.delete(e.code);
      if (e.code === "KeyW") this.tapSprint = false;
      this._guard();
    });
    addEventListener("blur", () => { this.keys.clear(); this.tapSprint = false; this._guard(); });

    canvas.addEventListener("click", () => { if (!this.locked) this.lock(); });
    const sync = () => {
      if (!this.locked) { this.keys.clear(); this.tapSprint = false; this._guard(); }
      onLockChange?.(this.locked);
    };
    document.addEventListener("pointerlockchange", sync);
    // Leaving the page (a mouse's back button, then forward) ends the pointer lock without a pointerlockchange event
    // when the browser keeps the page in its back/forward cache. A cached "locked" flag then stayed true on return: the
    // free cursor still turned the view, a click did not lock again and Esc had nothing to release. So "locked" asks the
    // document (a getter below), and a page shown again, or hidden, starts over with no keys held and no drag.
    addEventListener("pageshow", () => { this.dragging = false; this.dx = this.dy = 0; this.keys.clear(); this._guard(); sync(); });
    addEventListener("pagehide", () => { this.dragging = false; this.keys.clear(); this.tapSprint = false; });
    document.addEventListener("pointerlockerror", () => onLockChange?.(false));
    document.addEventListener("mousemove", (e) => {
      if (this.locked || this.dragging) { this.dx += e.movementX; this.dy += e.movementY; }
    });
    canvas.addEventListener("mousedown", (e) => { if (e.button === 0 && !this.locked) this.dragging = true; });
    addEventListener("mouseup", () => { this.dragging = false; });
    document.addEventListener("fullscreenchange", () => {
      if (document.fullscreenElement) navigator.keyboard?.lock?.(["KeyW", "KeyA", "KeyS", "KeyD", "KeyN", "KeyT"]).catch(() => {});
      else navigator.keyboard?.unlock?.();
    });
  }

  // Ctrl+W cannot be cancelled outside fullscreen: ask before the tab closes while Ctrl is held. The listener is there
  // only while Ctrl is down, as web.dev advises: a page with a beforeunload listener may be left out of the back/forward
  // cache (Firefox), and then the back button and forward again reload and decode the whole scene (9 s on a desktop
  // for the merged site) instead of showing it at once.
  _guard() {
    const want = this.sprintKey;
    if (want === !!this._unload) return;
    if (want) { this._unload = (e) => { e.preventDefault(); e.returnValue = ""; }; addEventListener("beforeunload", this._unload); }
    else { removeEventListener("beforeunload", this._unload); this._unload = null; }
  }

  get sprintKey() { return this.keys.has("ControlLeft") || this.keys.has("ControlRight"); }

  get locked() { return !!this.canvas && document.pointerLockElement === this.canvas; }

  lock() {
    const el = this.canvas;
    if (!el.requestPointerLock) return;
    try {
      // raw input (no OS acceleration) where supported; fall back to the plain call
      const p = el.requestPointerLock({ unadjustedMovement: true });
      p?.catch?.(() => el.requestPointerLock());
    } catch { el.requestPointerLock(); }
  }

  toggleFullscreen() {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen?.().catch(() => {});
  }

  get sprinting() { return this.sprintKey || this.tapSprint; }

  // Call once per frame; dt in seconds. World up is +Y (the splat mesh is levelled).
  update(camera, dt) {
    dt = Math.min(dt, 0.1);
    if (this.dx || this.dy) {
      const e = this._e.setFromQuaternion(camera.quaternion, "YXZ");
      const k = this.sens / this.zoom;
      e.y -= this.dx * k;
      e.x = THREE.MathUtils.clamp(e.x - this.dy * k, -1.55, 1.55);
      e.z = 0;
      camera.quaternion.setFromEuler(e);
      this.dx = this.dy = 0;
    }
    const k = this.keys;
    const fwd = (k.has("KeyW") ? 1 : 0) - (k.has("KeyS") ? 1 : 0);
    const right = (k.has("KeyD") ? 1 : 0) - (k.has("KeyA") ? 1 : 0);
    const up = (k.has("Space") || k.has("KeyE") ? 1 : 0) - (k.has("ShiftLeft") || k.has("ShiftRight") || k.has("KeyQ") ? 1 : 0);
    if (!fwd && !right && !up) return;
    const yaw = this._e.setFromQuaternion(camera.quaternion, "YXZ").y;
    this._f.set(-Math.sin(yaw), 0, -Math.cos(yaw));   // horizontal forward: height changes only with Space / Shift
    this._r.set(Math.cos(yaw), 0, -Math.sin(yaw));
    let h = Math.hypot(fwd, right) || 1;               // no faster on diagonals
    const v = this.getSpeed() * (this.sprinting ? this.sprint : 1) * dt;
    camera.position.addScaledVector(this._f, (fwd / h) * v).addScaledVector(this._r, (right / h) * v);
    camera.position.y += up * v;
  }
}

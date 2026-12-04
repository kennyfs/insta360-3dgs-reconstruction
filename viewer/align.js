// Alignment review (scenes with "align": true in scenes.json; each part = one captured section, named by parts[].part).
// Per part: show/hide, tint, and a small correction on top of the merge's placement: a shift along the building axes
// (u along the main corridor, v across, z up; the building runs at "align_angle", default 24 deg, in the merged frame),
// a turn about the vertical and a uniform scale, both about a pivot (u, v, z). Compare: B cycles all parts / only the
// selected one / all but the selected one. Nudge the selected part: I/K along u, J/L across (v), U/O up/down, ,/. turn,
// -/= scale, at the step chosen in the panel. Corrections are kept per scene in this browser and exported as JSON:
//   {"base": scene id, "angle": deg, "parts": {name: {"delta": 4x4 row-major in the merged frame (new = delta x old),
//    "du","dv","dz" (m), "yaw" (deg), "scale" (factor), "pivot": [u, v, z]}}}
import * as THREE from "three";

const TINTS = [[1, 0.5, 0.5], [0.5, 1, 0.5], [0.55, 0.7, 1], [1, 1, 0.45], [1, 0.5, 1], [0.5, 1, 1]];
const TINT_CSS = ["#e66", "#6d6", "#79f", "#ee5", "#e6e", "#6ee"];
const STEPS = { mm: [0.001, 0.005, 0.0005], cm: [0.01, 0.02, 0.001], dm: [0.1, 0.2, 0.01] }; // shift m, turn deg, scale

export class Align {
  constructor({ camera, frames, hud }) {
    this.camera = camera; this.frames = frames; this.cur = null; this.parts = []; this.st = null; this.mode = 0; this.step = "cm";
    this.el = document.createElement("div"); this.el.id = "align"; this.el.hidden = true;
    this.el.style.cssText = "margin-top:8px;padding-top:8px;border-top:1px solid var(--line);font-size:12px";
    hud.insertBefore(this.el, hud.querySelector("#help"));
    addEventListener("keydown", (e) => this.key(e));
    setInterval(() => this.showCam(), 400);
  }
  get on() { return !!this.cur?.align; }
  rb() { const a = THREE.MathUtils.degToRad(this.cur.align_angle ?? 24); return [Math.cos(a), Math.sin(a)]; }
  toB(m) { const [c, s] = this.rb(); return [c * m.x + s * m.y, -s * m.x + c * m.y, m.z]; } // merged frame -> u, v, z
  toM(b) { const [c, s] = this.rb(); return new THREE.Vector3(c * b[0] - s * b[1], s * b[0] + c * b[1], b[2]); }
  base() { return new THREE.Matrix4().compose(new THREE.Vector3().fromArray(this.cur.pos), new THREE.Quaternion().fromArray(this.cur.quat), new THREE.Vector3(1, 1, 1)); }
  camB() { return this.toB(this.camera.position.clone().applyMatrix4(this.base().invert())); }
  key0() { return `align:${this.cur.id}`; }
  load() { try { return JSON.parse(localStorage.getItem(this.key0())) ?? null; } catch { return null; } }
  save() { try { localStorage.setItem(this.key0(), JSON.stringify(this.st)); } catch { /* storage may be blocked */ } }
  ps(name) { return (this.st.parts[name] ??= { du: 0, dv: 0, dz: 0, yaw: 0, scale: 1, pivot: [-50, 11.7, 0], vis: true, tint: false }); }

  onScene(cur, parts) {
    this.cur = cur; this.parts = parts; this.mode = 0;
    this.el.hidden = !this.on; if (!this.on) return;
    this.st = this.load() ?? { sel: parts[0]?.name, parts: {} };
    for (const p of parts) this.ps(p.name);
    this.render();
  }
  onMesh(p) { if (this.on) this.apply(p); }

  delta(name) { // 4x4 in the merged frame
    const q = this.ps(name), pv = this.toM(q.pivot), t = this.toM([q.du, q.dv, q.dz]);
    return new THREE.Matrix4().makeTranslation(pv.x + t.x, pv.y + t.y, pv.z + t.z)
      .multiply(new THREE.Matrix4().makeRotationZ(THREE.MathUtils.degToRad(q.yaw)))
      .multiply(new THREE.Matrix4().makeScale(q.scale, q.scale, q.scale))
      .multiply(new THREE.Matrix4().makeTranslation(-pv.x, -pv.y, -pv.z));
  }
  apply(p) {
    const m = p.mesh; if (!m) return;
    const q = this.ps(p.name), M = this.base().multiply(this.delta(p.name)); M.decompose(m.position, m.quaternion, m.scale);
    const i = this.parts.indexOf(p) % TINTS.length; m.recolor.setRGB(...(q.tint ? TINTS[i] : [1, 1, 1]));
    const sel = p.name === this.st.sel; m.visible = this.mode === 1 ? sel : this.mode === 2 ? !sel && q.vis : q.vis;
    m.updateMatrixWorld(true); this.frames.invalidate();
  }
  applyAll() { for (const p of this.parts) this.apply(p); this.save(); }

  render() {
    const sel = this.st.sel, q = this.ps(sel), f = (x, d) => (+x).toFixed(d);
    const rows = this.parts.map((p, i) => {
      const r = this.ps(p.name);
      return `<label style="display:inline-flex;gap:4px;align-items:center;margin-right:8px"><input type="radio" name="asel" value="${p.name}" ${p.name === sel ? "checked" : ""}>` +
        `<input type="checkbox" data-vis="${p.name}" ${r.vis ? "checked" : ""} title="顯示">` +
        `<span data-tint="${p.name}" title="染色" style="cursor:pointer;display:inline-block;width:10px;height:10px;border-radius:2px;background:${r.tint ? TINT_CSS[i % TINT_CSS.length] : "#555"}"></span>${p.name}${p.state === 2 ? "" : " …"}</label>`;
    }).join("");
    const num = (k, v, st, d, w = 62) => `<input data-k="${k}" type="number" step="${st}" value="${f(v, d)}" style="width:${w}px;background:#2a2723;color:var(--ink);border:1px solid var(--line);border-radius:4px">`;
    this.el.innerHTML = `<b>對齊</b>　<span id="acam" style="color:var(--muted)"></span><div style="margin:4px 0">${rows}</div>
      <div>比較 <kbd>B</kbd>：<span id="amode">${["全部", "只看選取", "選取以外"][this.mode]}</span>　步距 <select id="astep">${Object.keys(STEPS).map((s) => `<option ${s === this.step ? "selected" : ""}>${s}</option>`).join("")}</select></div>
      <div style="margin-top:4px">${sel}：u ${num("du", q.du, 0.001, 3)} v ${num("dv", q.dv, 0.001, 3)} z ${num("dz", q.dz, 0.001, 3)} m</div>
      <div>旋轉 ${num("yaw", q.yaw, 0.01, 3)}° 縮放 ${num("scale", q.scale, 0.0005, 4)}</div>
      <div>支點 u ${num("p0", q.pivot[0], 0.1, 2, 58)} v ${num("p1", q.pivot[1], 0.1, 2, 50)} z ${num("p2", q.pivot[2], 0.1, 2, 50)} <button id="apcam">= 相機</button></div>
      <div style="margin-top:4px"><button id="areset">重設此部分</button> <button id="aexp">輸出 JSON</button> <button id="aimp">讀入 JSON</button></div>
      <div style="color:var(--muted);margin-top:2px"><kbd>I</kbd><kbd>K</kbd> u　<kbd>J</kbd><kbd>L</kbd> v　<kbd>U</kbd><kbd>O</kbd> z　<kbd>,</kbd><kbd>.</kbd> 旋轉　<kbd>-</kbd><kbd>=</kbd> 縮放　<kbd>T</kbd> 全部染色</div>`;
    const E = (s) => this.el.querySelector(s);
    this.el.querySelectorAll("input[name=asel]").forEach((r) => (r.onchange = () => { this.st.sel = r.value; this.applyAll(); this.render(); r.blur(); }));
    this.el.querySelectorAll("[data-vis]").forEach((c) => (c.onchange = () => { this.ps(c.dataset.vis).vis = c.checked; this.applyAll(); c.blur(); }));
    this.el.querySelectorAll("[data-tint]").forEach((c) => (c.onclick = () => { const r = this.ps(c.dataset.tint); r.tint = !r.tint; this.applyAll(); this.render(); }));
    this.el.querySelectorAll("[data-k]").forEach((x) => (x.onchange = () => {
      const k = x.dataset.k, v = +x.value; if (!Number.isFinite(v)) return;
      if (k[0] === "p") q.pivot[+k[1]] = v; else q[k] = v; this.applyAll(); x.blur();
    }));
    E("#astep").onchange = (e) => { this.step = e.target.value; e.target.blur(); };
    E("#apcam").onclick = () => { q.pivot = this.camB().map((v) => +v.toFixed(2)); this.applyAll(); this.render(); };
    E("#areset").onclick = () => { this.st.parts[sel] = { ...this.ps(sel), du: 0, dv: 0, dz: 0, yaw: 0, scale: 1 }; this.applyAll(); this.render(); };
    E("#aexp").onclick = () => this.exportJson();
    E("#aimp").onclick = () => this.importJson();
    for (const b of this.el.querySelectorAll("button")) b.addEventListener("click", () => b.blur());
    this.showCam();
  }
  showCam() {
    if (!this.on || this.el.hidden) return;
    const s = this.el.querySelector("#acam"); if (!s) return;
    const [u, v, z] = this.camB(); s.textContent = `相機 u ${u.toFixed(2)} v ${v.toFixed(2)} z ${z.toFixed(2)}`;
    if (this.parts.some((p) => p.state === 2 && !p._shown)) { for (const p of this.parts) p._shown = p.state === 2; this.render(); }
  }
  key(e) {
    if (!this.on || e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
    const q = this.ps(this.st.sel), [ds, dy, dk] = STEPS[this.step];
    const k = e.key.toLowerCase(), nudge = { i: ["du", ds], k: ["du", -ds], l: ["dv", ds], j: ["dv", -ds], u: ["dz", ds], o: ["dz", -ds], ".": ["yaw", dy], ",": ["yaw", -dy] }[k];
    if (nudge) { q[nudge[0]] = +(q[nudge[0]] + nudge[1]).toFixed(6); }
    else if (k === "=" || k === "+") q.scale = +(q.scale * (1 + dk)).toFixed(6);
    else if (k === "-") q.scale = +(q.scale / (1 + dk)).toFixed(6);
    else if (k === "b") { this.mode = (this.mode + 1) % 3; }
    else if (k === "t") { const on = !this.parts.every((p) => this.ps(p.name).tint); for (const p of this.parts) this.ps(p.name).tint = on; }
    else return;
    e.preventDefault(); this.applyAll(); this.render();
  }
  json() {
    const out = { base: this.cur.id, angle: this.cur.align_angle ?? 24, parts: {} };
    for (const p of this.parts) {
      const q = this.ps(p.name);
      if (!q.du && !q.dv && !q.dz && !q.yaw && q.scale === 1) continue;
      const d = this.delta(p.name).transpose().toArray(); // three.js stores column-major: transpose -> row-major
      out.parts[p.name] = { delta: [0, 1, 2, 3].map((r) => d.slice(4 * r, 4 * r + 4).map((x) => +x.toFixed(7))),
        du: q.du, dv: q.dv, dz: q.dz, yaw: q.yaw, scale: q.scale, pivot: q.pivot };
    }
    return out;
  }
  exportJson() {
    const s = JSON.stringify(this.json(), null, 1);
    navigator.clipboard?.writeText(s).catch(() => {});
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([s], { type: "application/json" }));
    a.download = `align_${this.cur.id}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  importJson() {
    const inp = document.createElement("input"); inp.type = "file"; inp.accept = ".json,application/json";
    inp.onchange = async () => {
      try {
        const j = JSON.parse(await inp.files[0].text());
        for (const [n, r] of Object.entries(j.parts ?? {})) Object.assign(this.ps(n), { du: r.du ?? 0, dv: r.dv ?? 0, dz: r.dz ?? 0, yaw: r.yaw ?? 0, scale: r.scale ?? 1, pivot: r.pivot ?? this.ps(n).pivot });
        this.applyAll(); this.render();
      } catch (err) { alert(`JSON: ${err}`); }
    };
    inp.click();
  }
}

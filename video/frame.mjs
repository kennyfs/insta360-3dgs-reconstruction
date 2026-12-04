// frame.mjs: the site frame shared by every scene, the same one the viewer's ?at= uses (index.html getPose/setPose):
// u along the main corridor, v across it, z up, in metres (scenes.json "to_merged" into the 1F corridor's frame, then
// turned by "align_angle", default 24 deg). Directions are heading (deg, 0 = +u, 90 = +v) and pitch (deg, up > 0).
// keys.json stores poses in this frame ("frame": "site"), so a shot can change scene without moving the camera;
// board.json and the players still use each scene's own viewer coordinates (pos, dir), converted here.
import * as THREE from "./lib/three.module.js";
const D = THREE.MathUtils.degToRad, R = THREE.MathUtils.radToDeg;

export function frameOf(meta) { // 4x4 matrices: file -> site (for the splat meshes), viewer <-> site
  if (!meta) throw new Error("no scene");
  const base = new THREE.Matrix4().compose(new THREE.Vector3().fromArray(meta.pos), new THREE.Quaternion().fromArray(meta.quat), new THREE.Vector3(1, 1, 1));
  let fileToSite, viewToSite;
  if (meta.to_merged) {
    fileToSite = new THREE.Matrix4().makeRotationZ(-D(meta.align_angle ?? 24)).multiply(new THREE.Matrix4().fromArray(meta.to_merged.flat()).transpose());
    viewToSite = fileToSite.clone().multiply(base.clone().invert());
  } else { // a scene of its own (e.g. kaigake_s4): its viewer frame turned Z-up, (x, y, z) -> (x, -z, y)
    viewToSite = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1);
    fileToSite = viewToSite.clone().multiply(base);
  }
  return { fileToSite, viewToSite, siteToView: viewToSite.clone().invert() };
}
export const dirOf = (heading, pitch) => { const h = D(heading), p = D(pitch); return [Math.cos(p) * Math.cos(h), Math.cos(p) * Math.sin(h), Math.sin(p)]; };
export const angOf = (d) => { const n = Math.hypot(...d); return [R(Math.atan2(d[1], d[0])), R(Math.asin(Math.max(-1, Math.min(1, d[2] / n))))]; };
// The old keys.json frame: each scene's viewer coordinates, Y up, yaw 0 = -Z, 90 = +X.
const oldDirOf = (yaw, pitch) => { const y = D(yaw), p = D(pitch); return [Math.sin(y) * Math.cos(p), Math.sin(p), -Math.cos(y) * Math.cos(p)]; };
const v3 = (a) => new THREE.Vector3().fromArray(a);
const wrap = (x) => ((((x + 180) % 360) + 360) % 360) - 180;

// Convert a keys.json document from scene viewer coordinates to the site frame (in place). Turns are kept: a key that
// was a full turn (360 deg) after the previous one still is.
export function convertDoc(doc, metas) {
  if (doc.frame === "site") return doc;
  for (const s of doc.shots) {
    const F = frameOf(metas[s.scene]); let prev = null;
    for (const k of s.keys) {
      const [h0, p] = angOf(v3(oldDirOf(k.yaw, k.pitch)).transformDirection(F.viewToSite).toArray());
      let h = h0;
      if (prev) { // the same turn as before: heading changes by +-(yaw change), the sign read from the transform
        const sgn = Math.sign(wrap(angOf(v3(oldDirOf(prev.yaw + 1, prev.pitch)).transformDirection(F.viewToSite).toArray())[0] - prev.h)) || -1;
        const want = prev.h + sgn * (k.yaw - prev.yaw); h = h0 + 360 * Math.round((want - h0) / 360);
      }
      prev = { yaw: k.yaw, pitch: k.pitch, h };
      k.pos = v3(k.pos).applyMatrix4(F.viewToSite).toArray().map((x) => +x.toFixed(3));
      k.yaw = +h.toFixed(2); k.pitch = +p.toFixed(2);
    }
  }
  doc.frame = "site"; return doc;
}
// A site-frame pose -> the scene's viewer coordinates, as board.json stores frames.
export function toView(F, pos, heading, pitch) {
  return { pos: v3(pos).applyMatrix4(F.siteToView).toArray(), dir: v3(dirOf(heading, pitch)).transformDirection(F.siteToView).toArray() };
}

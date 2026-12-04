// node retime.mjs IN OUT [maxTurn=60] [maxSpeed=8]: stretch only the key intervals whose camera turns faster than
// maxTurn deg/s (heading or pitch) or moves faster than maxSpeed m/s, using the editor's own curves (editor.html
// pathOf, "stop" keys included; a fresh object each time, since pathOf caches per shot object). Poses are untouched; later keys move later. Prints each shot's old and new length.
import { readFileSync, writeFileSync } from "node:fs";
const html = readFileSync(new URL("./editor.html", import.meta.url), "utf8");
const pathOf = new Function(html.slice(html.indexOf("function spline(T, Y)"), html.indexOf("const lenOf")) + "; return pathOf;")();
const [inp, out, mt = 60, ms = 8] = process.argv.slice(2);
const doc = JSON.parse(readFileSync(inp, "utf8"));
function peaks(s) { // per key interval: worst ratio of rate to limit
  const p = pathOf({ ...s }), K = s.keys, r = new Array(K.length - 1).fill(0); let prev = p(0);
  for (let t = 1 / 60; t <= K.at(-1).t + 1e-9; t += 1 / 60) {
    const q = p(t), i = Math.max(0, K.findIndex((k) => k.t >= t) - 1);
    const turn = Math.max(Math.abs(q.yaw - prev.yaw), Math.abs(q.pitch - prev.pitch)) * 60 / mt;
    const sp = Math.hypot(...q.pos.map((x, j) => x - prev.pos[j])) * 60 / ms;
    r[i] = Math.max(r[i], turn, sp); prev = q;
  }
  return r;
}
for (const s of doc.shots) {
  const L0 = s.keys.at(-1).t;
  for (let it = 0; it < 40; it++) {
    const r = peaks(s); if (r.every((x) => x <= 1.01)) break;
    const d = s.keys.slice(1).map((k, i) => (k.t - s.keys[i].t) * (r[i] > 1.01 ? Math.min(1.5, r[i] ** 0.8) : 1));
    for (let i = 1; i < s.keys.length; i++) s.keys[i].t = +(s.keys[i - 1].t + d[i - 1]).toFixed(3);
  }
  const L1 = s.keys.at(-1).t;
  console.log(s.name.padEnd(13), L0.toFixed(2), "->", L1.toFixed(2), L1 > L0 + 1e-3 ? `(+${(L1 - L0).toFixed(2)})` : "");
}
console.log("total", doc.shots.reduce((a, s) => a + s.keys.at(-1).t, 0).toFixed(2));
writeFileSync(out, JSON.stringify(doc, null, 1));

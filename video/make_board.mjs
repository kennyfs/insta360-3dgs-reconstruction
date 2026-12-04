// node make_board.mjs [KEYS] [BOARD] (default DATA/keys.json, DATA/board.json): what the editor's Save writes as board.json (every shot sampled at
// 60 fps, in each scene's viewer coordinates), without opening the editor. Uses editor.html's own curve code.
import { readFileSync, writeFileSync } from "node:fs";
import { SCENES, DATA } from "./config.mjs";
import { frameOf, toView, convertDoc } from "./frame.mjs";
const html = readFileSync(new URL("./editor.html", import.meta.url), "utf8");
const pathOf = new Function(html.slice(html.indexOf("function spline(T, Y)"), html.indexOf("const lenOf")) + "; return pathOf;")();
const [inp = `${DATA}/keys.json`, out = `${DATA}/board.json`] = process.argv.slice(2);
const metas = Object.fromEntries(JSON.parse(readFileSync(SCENES, "utf8")).map((m) => [m.id, m]));
const d = convertDoc(JSON.parse(readFileSync(inp, "utf8")), metas);
const board = { fps: 60, title: d.title, end: d.end, film: d.film, shots: d.shots.map((s) => {
  s.fov ??= 60; const p = pathOf(s), L = s.keys.at(-1).t, n = Math.round(L * 60) + 1, F = frameOf(metas[s.scene]), frames = [];
  for (let i = 0; i < n; i++) { const q = p(i / 60), v = toView(F, q.pos, q.yaw, q.pitch); frames.push({ pos: v.pos.map((x) => +x.toFixed(4)), dir: v.dir.map((x) => +x.toFixed(5)), fov: +q.fov.toFixed(2) }); }
  return { name: s.name, scene: s.scene, cap: s.cap?.some((x) => x) ? s.cap : null, cut: s.cut || undefined, capStart: s.capStart, capLen: s.capLen, frames, info: { seconds: L } };
}) };
writeFileSync(out, JSON.stringify(board));
console.log(out, board.shots.length, "shots", board.shots.reduce((a, s) => a + (s.frames.length - 1) / 60, 0).toFixed(2), "s");

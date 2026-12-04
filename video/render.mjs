// render.mjs PORT SHOT.json OUTDIR: render a camera path with render.html in the headless Chrome on PORT.
// SHOT.json: { "scene": id, "frames": [{ "pos": [x,y,z], "dir": [x,y,z], "fov": deg }, ...] }
// Writes OUTDIR/00000.jpg ... (JPEG q95, 1920x1080). Frames already on disk are skipped, so a run can resume.
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { URL } from "./config.mjs";

const [port, shotFile, outDir] = process.argv.slice(2);
const shot = JSON.parse(readFileSync(shotFile, "utf8"));
mkdirSync(outDir, { recursive: true });
const tabs = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
const tab = tabs.find((t) => t.type === "page");
const ws = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let id = 0; const wait = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id && wait.has(m.id)) { wait.get(m.id)(m); wait.delete(m.id); } });
const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; wait.set(i, (m) => (m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result))); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expr) => { const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };

await send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: `${URL}/render.html?scene=${shot.scene}${shot.ext !== undefined ? `&ext=${shot.ext ? 1 : 0}` : ""}` });
for (let i = 0; i < 200; i++) { await new Promise((r) => setTimeout(r, 100)); try { if (await evaluate("window.READY === true")) break; } catch { /* navigating */ } }
console.log(shot.scene, "load", JSON.stringify(await evaluate("R.load()")));
const t0 = Date.now(); let stuck = 0;
for (let i = 0; i < shot.frames.length; i++) {
  const out = `${outDir}/${String(i).padStart(5, "0")}.jpg`;
  if (existsSync(out)) continue;
  const f = shot.frames[i];
  const n = await evaluate(`R.frame(${JSON.stringify(f.pos)}, ${JSON.stringify(f.dir)}, ${f.fov ?? 60})`);
  if (n < 0) stuck++;
  const { data } = await send("Page.captureScreenshot", { format: "jpeg", quality: 95, clip: { x: 0, y: 0, width: 1920, height: 1080, scale: 1 } });
  writeFileSync(out, Buffer.from(data, "base64"));
  if (i % 100 === 0) console.log(`frame ${i}/${shot.frames.length} ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
console.log(`done ${shot.frames.length} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s, unsettled ${stuck}`);
ws.close();

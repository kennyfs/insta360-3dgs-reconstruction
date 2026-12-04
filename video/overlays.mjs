// overlays.mjs PORT BOARD.json OUTDIR: capture the film's layers (overlay.html, film.mjs) as one transparent 1920x1080
// PNG per video frame, OUTDIR/00000.png ... (frame k = film time k / board.fps). A frame that looks like the one before is a
// copy of it, so the long stretches with nothing changing cost nothing. Prints the frame count.
import { readFileSync, mkdirSync, writeFileSync, copyFileSync } from "node:fs";
import { URL } from "./config.mjs";
const [port, boardFile, outDir] = process.argv.slice(2);
const board = JSON.parse(readFileSync(boardFile, "utf8")); mkdirSync(outDir, { recursive: true });
const fps = board.fps ?? 30;
const doc = { ...board, shots: board.shots.map(({ frames, ...s }) => ({ ...s, keys: [{ t: (frames.length - 1) / fps }] })), fps: undefined };
const tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page");
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let id = 0; const wait = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id && wait.has(m.id)) { wait.get(m.id)(m); wait.delete(m.id); } });
const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; wait.set(i, (m) => (m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result))); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expr) => { const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
await send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
await send("Emulation.setDefaultBackgroundColorOverride", { color: { r: 0, g: 0, b: 0, a: 0 } });
await send("Page.navigate", { url: `${URL}/overlay.html` });
for (let i = 0; i < 100; i++) { await new Promise((r) => setTimeout(r, 100)); try { if (await evaluate("window.READY === true")) break; } catch { /* navigating */ } }
const total = await evaluate(`O.set(${JSON.stringify(doc)})`), N = Math.round(total * fps) + 1;
let prevKey = null, prev = null, shots = 0;
for (let k = 0; k < N; k++) {
  const key = await evaluate(`O.frame(${k / fps})`), out = `${outDir}/${String(k).padStart(5, "0")}.png`;
  if (key === prevKey) copyFileSync(prev, out);
  else { await evaluate("new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))");
    const { data } = await send("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width: 1920, height: 1080, scale: 1 } });
    writeFileSync(out, Buffer.from(data, "base64")); shots++; }
  prevKey = key; prev = out;
}
await send("Emulation.setDefaultBackgroundColorOverride", {});
console.log(`${N} frames, ${shots} captured`);
ws.close();

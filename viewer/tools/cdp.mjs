// Drive a Chrome tab over the DevTools protocol, without extra packages (Node 22 has WebSocket built in).
// Works for a desktop Chrome started with --remote-debugging-port=PORT and for Chrome on a phone after
//   adb forward tcp:PORT localabstract:chrome_devtools_remote
//
//   node cdp.mjs PORT open URL          open URL in a new tab (prints the tab id)
//   node cdp.mjs PORT nav MATCH URL     navigate the tab whose URL contains MATCH
//   node cdp.mjs PORT eval MATCH EXPR   evaluate EXPR in that tab and print the JSON result
//   node cdp.mjs PORT shot MATCH OUT    save a PNG screenshot of that tab
//   node cdp.mjs PORT close MATCH       close that tab
//   node cdp.mjs PORT list              list the tabs
import { writeFileSync } from "node:fs";

const [port, cmd, ...args] = process.argv.slice(2);
const base = `http://127.0.0.1:${port}`;
const tabs = async () => (await (await fetch(`${base}/json/list`)).json()).filter((t) => t.type === "page");
async function find(match) {
  const t = (await tabs()).find((t) => t.url.includes(match));
  if (!t) throw new Error(`no tab matches ${match}`);
  return t;
}
function session(tab) {
  const ws = new WebSocket(tab.webSocketDebuggerUrl);
  let id = 0;
  const waiting = new Map();
  ws.onmessage = (e) => { const m = JSON.parse(e.data); const w = waiting.get(m.id); if (w) { waiting.delete(m.id); m.error ? w.reject(new Error(m.error.message)) : w.resolve(m.result); } };
  const ready = new Promise((res, rej) => { ws.onopen = res; ws.onerror = () => rej(new Error("websocket failed")); });
  return { send: async (method, params = {}) => { await ready; return new Promise((resolve, reject) => { waiting.set(++id, { resolve, reject }); ws.send(JSON.stringify({ id, method, params })); }); },
    close: () => ws.close() };
}

if (cmd === "list") for (const t of await tabs()) console.log(t.id, t.url);
else if (cmd === "open") {
  const r = await fetch(`${base}/json/new?${encodeURIComponent(args[0])}`, { method: "PUT" });
  console.log((await r.json()).id);
} else if (cmd === "close") { const t = await find(args[0]); await fetch(`${base}/json/close/${t.id}`); }
else {
  const s = session(await find(args[0]));
  if (cmd === "nav") await s.send("Page.navigate", { url: args[1] });
  else if (cmd === "eval") {
    const r = await s.send("Runtime.evaluate", { expression: args[1], awaitPromise: true, returnByValue: true });
    console.log(JSON.stringify(r.exceptionDetails ? { error: r.exceptionDetails.exception?.description ?? r.exceptionDetails.text } : r.result.value));
  } else if (cmd === "shot") { const r = await s.send("Page.captureScreenshot", { format: "png" }); writeFileSync(args[1], Buffer.from(r.data, "base64")); }
  else throw new Error(`unknown command ${cmd}`);
  s.close();
}

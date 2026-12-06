// Run from a folder with playwright-core installed (npm install playwright-core; here $ENVD/tools/pw), with CHROME set to a
// chrome-headless-shell binary (e.g. under ~/.cache/ms-playwright). Software WebGL (SwiftShader) is enough for Spark;
// the screenshot needs a long timeout because every frame is rendered on the CPU.
// Headless check of the viewer: shot.mjs URL OUT.png [waitMs] [keys...]  -> screenshot + console errors.
import { chromium } from "playwright-core";
const [url, out, wait = "25000", ...keys] = process.argv.slice(2);
const b = await chromium.launch({ executablePath: process.env.CHROME, headless: true,
  args: ["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-webgl"] });
const p = await b.newPage({ viewport: { width: 1280, height: 720 } });
p.on("console", (m) => { if (["error", "warning"].includes(m.type())) console.log("[console." + m.type() + "]", m.text().slice(0, 300)); });
p.on("pageerror", (e) => console.log("[pageerror]", String(e).slice(0, 300)));
p.on("requestfailed", (r) => console.log("[requestfailed]", r.url()));
await p.goto(url, { waitUntil: "load" });
await p.waitForTimeout(+wait);
for (const k of keys) { await p.keyboard.press(k); await p.waitForTimeout(4000); }
console.log("stat:", await p.evaluate(() => document.getElementById("stat")?.textContent));
console.log("load hidden:", await p.evaluate(() => document.getElementById("load")?.classList.contains("hidden")));
try { await p.screenshot({ path: out, timeout: 90000, animations: "disabled" }); console.log("screenshot ok"); }
catch (e) { console.log("screenshot failed:", String(e).split("\n")[0]); }
await b.close();

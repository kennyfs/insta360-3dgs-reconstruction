// Headless test of on-demand parts: parts.mjs URL OUT.png "x,y,z;x,y,z;..."  (camera positions in viewer coords).
// Use ?budget= (millions of splats) in the URL. Prints each part's state (0 idle, 1 loading, 2 shown) and distance.
import { chromium } from "playwright-core";
const [url, out, path = ""] = process.argv.slice(2);
const b = await chromium.launch({ executablePath: process.env.CHROME, headless: true,
  args: ["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-webgl"] });
const p = await b.newPage({ viewport: { width: 960, height: 540 } });
p.on("console", (m) => { if (m.type() === "error") console.log("[console.error]", m.text().slice(0, 300)); });
p.on("pageerror", (e) => console.log("[pageerror]", String(e).slice(0, 300)));
p.on("requestfailed", (r) => console.log("[requestfailed]", r.url()));
let reqs = 0; p.on("request", (r) => { if (r.url().endsWith(".spz")) reqs++; });
const st = async (tag, pos) => { const d = await p.evaluate((q) => window.viewerDebug(q), pos ?? null);
  console.log(tag.padEnd(22), "|", d.parts.map((q) => `${q.url.match(/_(\d+)\.spz/)?.[1] ?? "-"}:s${q.state},d${q.d}`).join(" "), "| spz requests", reqs, "|", await p.evaluate(() => document.getElementById("stat").textContent)); };
await p.goto(url, { waitUntil: "load" });
await p.waitForTimeout(12000); await st("start");
for (const s of path.split(";").filter(Boolean)) { const pos = s.split(",").map(Number); await p.evaluate((q) => window.viewerDebug(q), pos); await p.waitForTimeout(7000); await st("at " + s); }
if (out !== "-") try { await p.screenshot({ path: out, timeout: 90000 }); console.log("screenshot ok"); } catch (e) { console.log("screenshot failed"); }
await b.close();

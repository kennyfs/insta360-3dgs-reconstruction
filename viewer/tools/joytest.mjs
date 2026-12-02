// Headless test of the touch controls (joystick.js) on a blank page: serve viewer/ with tools/joy.html next to
// joystick.js and lib/, then: CHROME=... node joytest.mjs http://127.0.0.1:PORT/joy.html OUT.png
import { chromium } from "playwright-core";
const b = await chromium.launch({ executablePath: process.env.CHROME, headless: true, args: ["--no-sandbox"] });
const p = await b.newPage({ viewport: { width: 800, height: 400 }, hasTouch: true, isMobile: true });
p.on("pageerror", (e) => console.log("[pageerror]", String(e).slice(0, 300)));
p.on("console", (m) => { if (m.type() === "error") console.log("[error]", m.text().slice(0, 200)); });
await p.goto(process.argv[2], { waitUntil: "load" }); await p.waitForTimeout(1500);
// dispatch at a screen point to whatever element is there (pointer capture is not simulated: moves go to the same target)
const tgt = new Map();
const ev = (type, id, x, y) => p.evaluate(([type, id, x, y, prev]) => {
  const el = prev ? document.querySelector(prev) : document.elementFromPoint(x, y);
  el.dispatchEvent(new PointerEvent(type, { pointerId: id, pointerType: "touch", clientX: x, clientY: y, bubbles: true, cancelable: true }));
  return el.className || el.id || el.tagName; }, [type, id, x, y, type === "pointerdown" ? null : tgt.get(id)])
  .then((n) => { if (type === "pointerdown") tgt.set(id, n === "c" ? "#c" : "." + n.split(" ")[0]); return n; });
const st = (n = 1, dt = 0.05) => p.evaluate(([n, dt]) => window.step(n, dt), [n, dt]);
const on = () => p.evaluate(() => [...document.querySelectorAll(".tpad b.on, .tud b.on")].map((x) => x.className.split(" ")[0]).join(","));
const box = await p.evaluate(() => { const r = (s) => { const q = document.querySelector(s).getBoundingClientRect(); return [q.left, q.top, q.width, q.height].map(Math.round); };
  return { pad: r(".tpad"), ud: r(".tud") }; });
console.log("boxes", JSON.stringify(box));
const [px, py, pw] = box.pad, cx = px + pw / 2, cy = py + pw / 2;
console.log("start             ", await st(1));
console.log("down on", await ev("pointerdown", 1, cx, py + 20)); console.log("pad forward       ", await st(20), "| on", await on());
await ev("pointermove", 1, px + pw - 20, py + 20); console.log("slide to fwd-right ", await st(20), "| on", await on());
await ev("pointerup", 1, px + pw - 20, py + 20); console.log("released          ", await st(20), "| on", await on());
const [ux, uy, uw, uh] = box.ud;
await ev("pointerdown", 2, ux + uw / 2, uy + 20); console.log("up button         ", await st(20), "| on", await on());
await ev("pointerdown", 3, 400, 150); await ev("pointermove", 3, 450, 130); console.log("up + look drag    ", await st(1), "| on", await on());
await ev("pointerup", 2, ux + uw / 2, uy + 20); await ev("pointerup", 3, 450, 130);
await ev("pointerdown", 4, ux + uw / 2, uy + uh - 20); console.log("down button       ", await st(20), "| on", await on()); await ev("pointerup", 4, ux + uw / 2, uy + uh - 20);
await ev("pointerdown", 5, 380, 200); await ev("pointerdown", 6, 420, 200); await ev("pointermove", 5, 300, 200); await ev("pointermove", 6, 500, 200);
console.log("pinch out         ", await st(1)); await ev("pointerup", 5, 300, 200); await ev("pointerup", 6, 500, 200);
console.log("hint gone:", await p.evaluate(() => document.querySelector(".lookhint").classList.contains("gone")));
await p.screenshot({ path: process.argv[3] }); await b.close();

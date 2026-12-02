// Headless test of the touch controls (joystick.js) on a blank page: serve viewer/ with tools/joy.html next to
// joystick.js and lib/, then: CHROME=... node joytest.mjs http://127.0.0.1:PORT/joy.html
import { chromium } from "playwright-core";
const b = await chromium.launch({ executablePath: process.env.CHROME, headless: true, args: ["--no-sandbox"] });
const p = await b.newPage({ viewport: { width: 800, height: 400 }, hasTouch: true, isMobile: true });
p.on("pageerror", (e) => console.log("[pageerror]", String(e).slice(0, 300)));
await p.goto(process.argv[2], { waitUntil: "load" }); await p.waitForTimeout(1500);
const tgt = new Map();
const ev = (type, id, x, y) => p.evaluate(([type, id, x, y, prev]) => {
  const el = prev ? document.querySelector(prev) : document.elementFromPoint(x, y);
  el.dispatchEvent(new PointerEvent(type, { pointerId: id, pointerType: "touch", clientX: x, clientY: y, bubbles: true, cancelable: true }));
  return el.id ? "#" + el.id : "." + el.className.split(" ")[0]; }, [type, id, x, y, type === "pointerdown" ? null : tgt.get(id)])
  .then((n) => { if (type === "pointerdown") tgt.set(id, n); return n; });
const st = (n = 1, dt = 0.05) => p.evaluate(([n, dt]) => window.step(n, dt), [n, dt]);
const vis = () => p.evaluate(() => getComputedStyle(document.querySelector(".fstick")).display + " " + [...document.querySelectorAll(".tud b.on")].map((x) => x.className.split(" ")[0]).join(","));
const ud = await p.evaluate(() => { const q = document.querySelector(".tud").getBoundingClientRect(); return [q.left, q.top, q.width, q.height].map(Math.round); });
console.log("start           ", await st(1));
console.log("down", await ev("pointerdown", 1, 150, 250)); await ev("pointermove", 1, 150, 200); console.log("stick full fwd  ", await st(20), "|", await vis());
await ev("pointermove", 1, 175, 250); console.log("stick half right", await st(20), "|", await vis());
await ev("pointerup", 1, 175, 250); console.log("released        ", await st(20), "|", await vis());
await ev("pointerdown", 2, ud[0] + ud[2] / 2, ud[1] + 20); console.log("up button       ", await st(20), "|", await vis());
await ev("pointerdown", 3, 150, 250); await p.waitForTimeout(400); await ev("pointermove", 3, 150, 200);
await ev("pointerdown", 4, 600, 150); await p.waitForTimeout(0); await ev("pointermove", 4, 650, 150);
console.log("up+stick+look   ", await st(10), "|", await vis());
for (const [i, x, y] of [[2, ud[0] + 30, ud[1] + 20], [3, 150, 200], [4, 650, 150]]) await ev("pointerup", i, x, y);
await ev("pointerdown", 5, 380, 200); await ev("pointerdown", 6, 420, 200); await ev("pointermove", 5, 300, 200); await ev("pointermove", 6, 500, 200);
console.log("pinch out       ", await st(1), "|", await vis());
await b.close();

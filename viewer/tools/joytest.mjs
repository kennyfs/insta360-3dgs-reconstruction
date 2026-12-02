// Headless test of the touch controls (joystick.js) on a blank page: serve viewer/ with tools/joy.html next to
// joystick.js and lib/, then: CHROME=... node joytest.mjs http://127.0.0.1:PORT/joy.html
import { chromium } from "playwright-core";
const b = await chromium.launch({ executablePath: process.env.CHROME, headless: true, args: ["--no-sandbox"] });
const p = await b.newPage({ viewport: { width: 800, height: 400 }, hasTouch: true, isMobile: true });
p.on("pageerror", (e) => console.log("[pageerror]", String(e).slice(0, 300)));
p.on("console", (m) => { if (m.type() === "error") console.log("[error]", m.text().slice(0, 200)); });
await p.goto(process.argv[2], { waitUntil: "load" }); await p.waitForTimeout(1500);
const ev = (type, id, x, y) => p.evaluate(([type, id, x, y]) => document.getElementById("c").dispatchEvent(
  new PointerEvent(type, { pointerId: id, pointerType: "touch", clientX: x, clientY: y, bubbles: true, cancelable: true })), [type, id, x, y]);
const st = (n = 1, dt = 0.05) => p.evaluate(([n, dt]) => window.step(n, dt), [n, dt]);
const shown = () => p.evaluate(() => getComputedStyle(document.querySelector(".fstick")).display);
console.log("start          ", await st(1));
await ev("pointerdown", 1, 150, 250); await ev("pointermove", 1, 150, 200);
console.log("stick up 50px  ", await st(20), "| stick", await shown());
await ev("pointermove", 1, 200, 250); console.log("stick right    ", await st(20));
await ev("pointerup", 1, 200, 250); console.log("released       ", await st(20), "| stick", await shown());
await ev("pointerdown", 2, 600, 200); await ev("pointermove", 2, 650, 180); await ev("pointerup", 2, 650, 180);
console.log("look drag 50,-20", await st(1), "| stick", await shown());
await ev("pointerdown", 3, 380, 200); await ev("pointerdown", 4, 420, 200);
await ev("pointermove", 3, 330, 200); await ev("pointermove", 4, 470, 200); await ev("pointermove", 3, 300, 200); await ev("pointermove", 4, 500, 200);
console.log("pinch out      ", await st(1), "| stick", await shown());
await ev("pointerup", 3, 300, 200); await ev("pointerup", 4, 500, 200);
await ev("pointerdown", 5, 100, 200); await p.waitForTimeout(400); await ev("pointerdown", 6, 600, 200);
await ev("pointermove", 5, 100, 150); await ev("pointermove", 6, 640, 200);
console.log("stick + look   ", await st(10), "| stick", await shown());
await b.close();

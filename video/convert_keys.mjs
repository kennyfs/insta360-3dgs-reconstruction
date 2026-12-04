// node convert_keys.mjs IN OUT: a keys.json in scene viewer coordinates -> the site frame (frame.mjs). Already-converted files are copied.
import { readFileSync, writeFileSync } from "node:fs";
import { SCENES, DATA } from "./config.mjs";
import { convertDoc } from "./frame.mjs";
const metas = Object.fromEntries(JSON.parse(readFileSync(SCENES, "utf8")).map((m) => [m.id, m]));
const [inp, out] = process.argv.slice(2);
const doc = JSON.parse(readFileSync(inp, "utf8"));
writeFileSync(out, JSON.stringify(convertDoc(doc, metas), null, 1));
for (const s of doc.shots) console.log(s.name.padEnd(13), s.scene.padEnd(10), s.keys.map((k) => `[${k.pos.map((x) => x.toFixed(1))}] h${k.yaw.toFixed(0)} p${k.pitch.toFixed(0)}`).join("  "));

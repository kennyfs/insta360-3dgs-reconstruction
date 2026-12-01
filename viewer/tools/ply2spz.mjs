// node ply2spz.mjs IN.ply OUT.spz [maxSh=3] [qx qy qz qw]  -- transcode (and optionally rotate) a 3DGS PLY to SPZ with Spark
import fs from "node:fs";
import { transcodeSpz } from "@sparkjsdev/spark";
const [inp, out, maxSh = "3", qx, qy, qz, qw] = process.argv.slice(2);
const quaternion = qw !== undefined ? [qx, qy, qz, qw].map(Number) : [0, 0, 0, 1];
const t = Date.now();
const fileBytes = new Uint8Array(fs.readFileSync(inp));
const r = await transcodeSpz({ inputs: [{ fileBytes, pathOrUrl: inp, transform: { quaternion } }], maxSh: Number(maxSh) });
fs.writeFileSync(out, r.fileBytes);
console.log(`spz ${out} ${(r.fileBytes.length / 1e6).toFixed(1)} MB from ${(fileBytes.length / 1e6).toFixed(1)} MB in ${(Date.now() - t) / 1000}s`);
